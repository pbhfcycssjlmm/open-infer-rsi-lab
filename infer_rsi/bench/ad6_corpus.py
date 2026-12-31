#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""AD-6 Autonomous Driving & Smart Cockpit Cloud Benchmark Corpus & Vision Loader.

Provides authentic, high-diversity autonomous driving and smart cockpit workloads
with strict provenance for real multi-camera surround-view datasets:
  - Native loader for commercial-open `PandaSet` (`CC BY 4.0`, 6-camera
    surround-view via HTTP-Range `prepare-pandaset`), optional `nuScenes
    v1.0-mini` (`CC BY-NC-SA`, local R&D), arbitrary real image directories,
    and JSONL manifests.
  - Hard anti-fake gate: formal AD-6 runs MUST supply `--vision-dataset-dir`
    (`vision_data_source` in `{"real_pandaset", "real_nuscenes", "real_dir"}`); programmatic
    synthetic 4-cam PNG generation (`synthetic_ut_only`) is permitted ONLY when
    explicitly unlocked via `--allow-synthetic-vision` for zero-NPU CI tests.
  - Combinatorial automotive text corpus (>=28 cities/roads, >=18 weather/light
    conditions, >=24 car-control Function-Call JSON schemas, >=20 EV/ADAS/sensor
    fault cases, >=18 manual/traffic-law sections, >=24 fleet multi-tenant & V2X
    warning scenarios) plus optional real DriveLM / QA text dataset ingestion.
  - Quantitative `audit_corpus_diversity()` verifier with zero mechanical filler.
"""
from __future__ import annotations

import argparse
import base64
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import random
import re
import struct
from typing import Any
import zlib

from infer_rsi.bench import commercial_composite as cc

VISION_SOURCE_REAL_PANDASET = "real_pandaset"
VISION_SOURCE_REAL_NUSCENES = "real_nuscenes"
VISION_SOURCE_REAL_DIR = "real_dir"
VISION_SOURCE_SYNTHETIC_UT = "synthetic_ut_only"
VALID_VISION_SOURCES = frozenset({
    VISION_SOURCE_REAL_PANDASET,
    VISION_SOURCE_REAL_NUSCENES,
    VISION_SOURCE_REAL_DIR,
    VISION_SOURCE_SYNTHETIC_UT,
})

NUSCENES_DEFAULT_CAMS: tuple[str, ...] = (
    "CAM_FRONT",
    "CAM_FRONT_LEFT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK",
)
NUSCENES_ALL_CAMS: tuple[str, ...] = (
    "CAM_FRONT",
    "CAM_FRONT_LEFT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
)
_IMAGE_EXTS = frozenset({".jpg", ".jpeg", ".png", ".webp"})

# >= 28 real cities, elevated expressways, interchanges, bridges & highways
AD_CITIES_AND_ROADS: tuple[dict[str, str], ...] = (
    {"city": "上海", "road": "南北高架延安路立交段", "scene": "高架合流匝道", "speed_limit": "80"},
    {"city": "上海", "road": "中环外圈沪嘉高速入口", "scene": "多车道连续变道", "speed_limit": "80"},
    {"city": "北京", "road": "京藏高速八达岭长下坡", "scene": "山区重载货车混行", "speed_limit": "70"},
    {"city": "北京", "road": "东三环国贸桥晚高峰主路", "scene": "拥堵加塞与公交专用道", "speed_limit": "80"},
    {"city": "深圳", "road": "北环大道梅林关潮汐车道", "scene": "早晚高峰可变车道", "speed_limit": "80"},
    {"city": "深圳", "road": "深南大道科技园核心十字路口", "scene": "密集非机动车穿行", "speed_limit": "60"},
    {"city": "广州", "road": "华南快速干线黄埔立交", "scene": "复杂五层立体互通", "speed_limit": "80"},
    {"city": "广州", "road": "广深沿江高速虎门二桥段", "scene": "跨江横风与大车并行", "speed_limit": "100"},
    {"city": "杭州", "road": "秋石高架半山隧道群", "scene": "连续隧道明暗交替", "speed_limit": "80"},
    {"city": "杭州", "road": "文一路地下通道城西出口", "scene": "地库出地面强逆光", "speed_limit": "60"},
    {"city": "成都", "road": "绕城高速成雅立交内环", "scene": "多岔口高频切出", "speed_limit": "100"},
    {"city": "成都", "road": "天府大道南段金融城商圈", "scene": "多股左转待转区", "speed_limit": "60"},
    {"city": "重庆", "road": "黄桷湾五层立体立交桥", "scene": "GPS 弱信号多层盘桥", "speed_limit": "60"},
    {"city": "重庆", "road": "内环快速真武山隧道段", "scene": "坡道弯道叠加盲区", "speed_limit": "80"},
    {"city": "苏州", "road": "独墅湖大道隧道及星湖街口", "scene": "园区通勤高频红绿灯", "speed_limit": "60"},
    {"city": "南京", "road": "应天大街长江隧道江北出口", "scene": "过江隧道收费广场", "speed_limit": "80"},
    {"city": "武汉", "road": "二环线水果湖隧道至梨园", "scene": "湖滨弯道与施工围挡", "speed_limit": "70"},
    {"city": "武汉", "road": "白沙洲长江大桥高架引桥", "scene": "桥面伸缩缝与大车流", "speed_limit": "80"},
    {"city": "西安", "road": "绕城高速曲江收费站ETC区", "scene": "无标线广口收费广场", "speed_limit": "40"},
    {"city": "天津", "road": "滨海新区京津塘高速终点", "scene": "港口集卡密集编队", "speed_limit": "100"},
    {"city": "合肥", "road": "金寨路高架南二环立交", "scene": "高架下桥汇入辅道", "speed_limit": "80"},
    {"city": "长沙", "road": "湘江新区梅溪湖梅澜坊路段", "scene": "学区斑马线与临停车辆", "speed_limit": "50"},
    {"city": "青岛", "road": "胶州湾跨海大桥红岛段", "scene": "海雾横风高架长桥", "speed_limit": "100"},
    {"city": "宁波", "road": "舟山跨海大桥金塘大桥段", "scene": "强侧风跨海高速", "speed_limit": "100"},
    {"city": "厦门", "road": "环岛路演武大桥观景高架", "scene": "低矮海面弯道桥梁", "speed_limit": "60"},
    {"city": "郑州", "road": "京广快速路北三环互通", "scene": "快速路施工缩减车道", "speed_limit": "70"},
    {"city": "沈阳", "road": "沈大高速苏家屯冰雪路段", "scene": "低温压实雪面低附着", "speed_limit": "80"},
    {"city": "昆明", "road": "昆磨高速元江长坡避险车道", "scene": "高原多弯连续长下坡", "speed_limit": "80"},
)

# >= 18 weather, lighting & visibility conditions
AD_WEATHER_LIGHTING: tuple[dict[str, str], ...] = (
    {"code": "heavy_rain_glare", "desc": "特大暴雨伴随夜间对向远光灯积水反光", "vis_m": "65"},
    {"code": "dense_radiation_fog", "desc": "清晨团雾能见度骤降且车道线模糊", "vis_m": "45"},
    {"code": "low_sunset_backlit", "desc": "傍晚低角度夕阳直照前视摄像头强逆光", "vis_m": "320"},
    {"code": "tunnel_exit_bloom", "desc": "出隧道瞬间强日光过曝与白洞效应", "vis_m": "180"},
    {"code": "wet_asphalt_mirror", "desc": "雨后湿滑沥青路面形成路灯倒影干扰", "vis_m": "240"},
    {"code": "sleet_black_ice", "desc": "冻雨雨夹雪桥面结暗冰且摩擦系数骤降", "vis_m": "140"},
    {"code": "night_unlit_rural", "desc": "无路灯城郊快速路仅靠近光灯照明", "vis_m": "85"},
    {"code": "sandstorm_haze", "desc": "北方春季浮尘扬沙致激光雷达回波噪点增多", "vis_m": "110"},
    {"code": "led_flicker_cbd", "desc": "商圈高频 LED 广告牌频闪干扰交通灯识别", "vis_m": "400"},
    {"code": "overcast_drizzle", "desc": "阴天细雨伴随前车卷起持续水雾", "vis_m": "210"},
    {"code": "dawn_blue_hour", "desc": "黎明微光时段冷色调低对比度场景", "vis_m": "280"},
    {"code": "snow_glare_noon", "desc": "雪后正午强反射致地面白色标线难辨", "vis_m": "260"},
    {"code": "coastal_salt_mist", "desc": "沿海盐雾水汽附着侧视镜头边缘", "vis_m": "170"},
    {"code": "urban_viaduct_shadow", "desc": "高架桥下明暗条纹投影高频交替", "vis_m": "350"},
    {"code": "thunderstorm_squall", "desc": "强对流雷暴阵风伴随断枝飘落物", "vis_m": "75"},
    {"code": "clear_night_highway", "desc": "晴朗夜间高速长距尾灯追踪场景", "vis_m": "450"},
    {"code": "smog_backlight_morning", "desc": "早高峰轻度雾霾叠加东向逆光", "vis_m": "230"},
    {"code": "underground_garage_dim", "desc": "暗光环氧地坪地下车库强镜面反光", "vis_m": "55"},
)

# >= 24 authentic vehicle-control Function-Call JSON tool schemas
AD_TOOL_SCHEMAS: tuple[dict[str, Any], ...] = (
    {"name": "set_hvac_zone_temp", "desc": "调节指定分区空调温度与除湿模式", "params": {"zone": ["driver", "passenger", "rear_left", "rear_right", "all"], "temp_c": "16.0..32.0", "ac_mode": ["auto", "eco", "max_cool", "defog"]}},
    {"name": "set_hvac_airflow", "desc": "调节空调风量档位与吹风方向", "params": {"zone": ["front", "rear", "all"], "fan_level": "0..7", "direction": ["face", "foot", "windshield", "auto"]}},
    {"name": "control_window_position", "desc": "控制车窗开度百分比与透气缝隙", "params": {"window": ["driver", "passenger", "rear_left", "rear_right", "all"], "open_pct": "0..100"}},
    {"name": "set_seat_comfort", "desc": "设置座椅加热、通风与气压按摩模式", "params": {"seat": ["driver", "passenger", "rear_left", "rear_right"], "mode": ["heat", "vent", "massage"], "level": "0..3"}},
    {"name": "adjust_seat_memory", "desc": "调用座椅记忆位置、腿托或零重力小憩姿态", "params": {"seat": ["driver", "passenger", "rear_right"], "preset": ["mem_1", "mem_2", "zero_gravity", "nap", "restore"]}},
    {"name": "set_ambient_lighting", "desc": "调节车内氛围灯色彩主题、呼吸节奏与亮度", "params": {"enabled": "bool", "theme": ["ocean", "aurora", "amber", "forest", "music_sync"], "brightness_pct": "0..100"}},
    {"name": "nav_set_route_waypoints", "desc": "设置导航目的地、途经点、充电站与避堵偏好", "params": {"destination": "str", "waypoints": "list[str]", "policy": ["fastest", "no_toll", "prefer_noa", "min_charge_stops"]}},
    {"name": "noa_lane_change_control", "desc": "配置高速/城区 NOA 变道激进程度、触发确认或指令变道", "params": {"action": ["left_lane", "right_lane", "set_style", "exit_ramp_now"], "style": ["conservative", "standard", "agile"]}},
    {"name": "apa_avp_parking_control", "desc": "启动自动泊车 APA、遥控泊车 RPA 或记忆泊车 AVP", "params": {"mode": ["apa_auto", "rpa_remote", "avp_memory", "park_out_left", "park_out_right", "cancel"], "slot_id": "str"}},
    {"name": "set_sentry_guard_mode", "desc": "开启或关闭离车哨兵模式、碰撞录制灵敏度与告警推送", "params": {"enabled": "bool", "sensitivity": ["low", "standard", "high"], "low_soc_cutoff_pct": "15..30"}},
    {"name": "control_sunroof_shade", "desc": "控制全景天幕调光等级或遮阳帘开合百分比", "params": {"target": ["glass_tint", "sunshade", "tilt_glass"], "level_pct": "0..100"}},
    {"name": "control_side_mirrors", "desc": "控制外后视镜折叠、展开、倒车下翻或电加热除霜", "params": {"action": ["fold", "unfold", "heat_on", "heat_off", "auto_dip_toggle"]}},
    {"name": "control_wiper_washer", "desc": "控制前后雨刮档位、雨量感应灵敏度及玻璃水喷洗", "params": {"blade": ["front", "rear"], "mode": ["off", "auto", "low", "high", "wash_once"]}},
    {"name": "set_powertrain_drive_mode", "desc": "切换整车驾驶模式与空气悬架高度阻尼", "params": {"drive_mode": ["eco", "comfort", "sport", "snow", "mud_sand"], "suspension": ["low", "standard", "high"]}},
    {"name": "set_regen_braking_level", "desc": "调节单踏板模式与动能回收制动力度", "params": {"level": ["off", "low", "standard", "strong"], "creep_enabled": "bool"}},
    {"name": "control_charge_schedule", "desc": "控制充电口盖板、预约谷电时段与充电上限 SOC", "params": {"action": ["open_port", "close_port", "schedule", "stop_now"], "limit_soc_pct": "50..100", "start_hour": "0..23"}},
    {"name": "set_ar_hud_display", "desc": "配置 AR-HUD 抬头显示视图模式、高度与雪地配色", "params": {"mode": ["minimal", "standard", "ar_noa", "snow_contrast"], "brightness_pct": "10..100"}},
    {"name": "control_rear_entertainment", "desc": "控制后排娱乐屏开关、护眼儿童锁与投屏内容", "params": {"action": ["power_on", "power_off", "child_lock", "play_media"], "content_query": "str"}},
    {"name": "control_rear_child_lock", "desc": "锁止或解锁后排左右车门及车窗儿童安全锁", "params": {"side": ["left", "right", "both"], "locked": "bool", "require_park_for_unlock": "bool"}},
    {"name": "control_power_trunk", "desc": "开启或关闭电动尾门及记忆开启高度（仅限 P 档）", "params": {"action": ["open", "close", "stop"], "max_height_pct": "50..100"}},
    {"name": "control_cabin_fragrance", "desc": "切换车载香氛通道、香型与释放浓度", "params": {"enabled": "bool", "channel": "1..3", "intensity": ["light", "medium", "rich"]}},
    {"name": "set_steering_wheel_heater", "desc": "控制方向盘加热档位与自动随温度启停", "params": {"level": "0..3", "auto_with_hvac": "bool"}},
    {"name": "trigger_battery_precondition", "desc": "导航赴超充站前预热或预冷动力电池至最佳快充温窗", "params": {"enabled": "bool", "target_charger_kw": "120..480", "eta_min": "5..60"}},
    {"name": "lock_dashcam_emergency_clip", "desc": "立即锁定行车记录仪前/后/侧四路紧急视频片段防覆盖", "params": {"duration_sec": "30..180", "cameras": ["front", "left", "right", "rear", "all"], "reason": "str"}},
)

# >= 20 EV powertrain, ADAS domain controller & sensor troubleshooting cases
AD_TROUBLESHOOTING_CASES: tuple[dict[str, str], ...] = (
    {"id": "DTC-LIDAR-01", "subsys": "车顶激光雷达", "symptom": "泥水遮挡导致点云有效回波率跌破 35%，高速 NOA 自动降级为 LCC", "action": "触发喷水清洗并在安全靠边后检查镜窗镀膜"},
    {"id": "DTC-RADAR-02", "subsys": "前向4D毫米波雷达", "symptom": "保险杠轻微剐蹭后雷达水平偏角漂移 2.4 度，前车横移误报警", "action": "关闭主动超车功能并预约售后静态标定"},
    {"id": "DTC-BMS-03", "subsys": "高压动力电池BMS", "symptom": "低温静置后第 4 模组电芯压差达 68mV，快充功率限制在 45kW", "action": "慢充至 100% 触发主动均衡并上传云端电芯健康日志"},
    {"id": "DTC-MDC-04", "subsys": "智驾域控算力板", "symptom": "夏季暴晒启动时液冷回路流量偏低，SoC 结温逼近 98°C 触发降频", "action": "拉升电子水泵占空比至 90% 并检测冷却液液位与气阻"},
    {"id": "DTC-GNSS-05", "subsys": "高精定位GNSS/IMU", "symptom": "立交桥下 RTK 差分信号多径失锁，航位推算横向误差超 0.8 米", "action": "切换视觉里程计与车道线融合定位，出遮挡后自动重锁定"},
    {"id": "DTC-CANFD-06", "subsys": "底盘线控CAN-FD总线", "symptom": "瞬时电磁干扰引发制动冗余节点总线 Bus-Off 重传 3 帧", "action": "自动切至备份制动通道并记录线束屏蔽接地阻抗"},
    {"id": "DTC-EPS-07", "subsys": "线控转向EPS", "symptom": "低速原地打方向时力矩传感器零位漂移 0.45Nm，NOA 居中微偏右", "action": "保持双手扶握并在平直道路执行转向角零点自学习"},
    {"id": "DTC-USS-08", "subsys": "超声波泊车雷达", "symptom": "暴雨积水附着探头表面引发 APA 低速误报 30cm 虚拟障碍", "action": "切换纯视觉 BEV 车位感知并擦拭前后保 12 颗探头"},
    {"id": "DTC-CAM-09", "subsys": "前视8MP主摄像头", "symptom": "前风挡内侧低温起雾导致视觉车道线置信度跌破 0.5", "action": "自动联动前风挡电加热与最大除雾风道 120 秒"},
    {"id": "DTC-TPMS-10", "subsys": "胎压监测TPMS", "symptom": "左后轮胎压 5 分钟内由 2.5 bar 缓降至 2.15 bar 且胎温升 6°C", "action": "触发慢漏气预警，建议降速至 70km/h 内驶往最近服务区"},
    {"id": "DTC-HVIL-11", "subsys": "高压互锁HVIL", "symptom": "涉水路段通过后快充口互锁回路绝缘阻值短暂接近 520Ω/V 阈值", "action": "驻车干燥并禁止立即直流快充，待绝缘自检恢复正常"},
    {"id": "DTC-V2X-12", "subsys": "车联网5G T-Box", "symptom": "山区隧道群频繁切换基站导致云端 V2X 预警心跳抖动超 1.8s", "action": "自动启用端侧缓存路网策略并在信号恢复后补齐上报"},
    {"id": "DTC-OBC-13", "subsys": "车载充电机OBC", "symptom": "老旧小区交流桩接地不良触发 CP 引导信号异常中断充电", "action": "提示更换合规接地充电桩并记录电网波动波形"},
    {"id": "DTC-AIRSUS-14", "subsys": "双腔空气悬架", "symptom": "连续烂路高频调节后打气泵热保护，车身高度锁定标准档", "action": "冷却 10 分钟后自动恢复高度调节，避免剧烈越野冲击"},
    {"id": "DTC-DMS-15", "subsys": "驾驶员疲劳监测DMS", "symptom": "佩戴强反光偏光墨镜致视线追踪置信度下降，触发脱手提醒升级", "action": "切换方向盘电容握感融合判定并缩短接管提示间隔"},
    {"id": "DTC-INV-16", "subsys": "前驱碳化硅电驱逆变器", "symptom": "连续山路满载爬坡致 IGBT/SiC 结温达 135°C，峰值扭矩线性下调 15%", "action": "保持散热风扇全速运转并在坡顶平滑回落功率"},
    {"id": "DTC-HEAT-17", "subsys": "热泵空调九通阀", "symptom": "-15°C 极寒工况下热泵化霜周期延长，乘员舱制热切换 PTC 辅助", "action": "优先保障前风挡除霜与电池保温并提示续航动态修正"},
    {"id": "DTC-AVP-18", "subsys": "跨层记忆泊车建图", "symptom": "地库翻新重涂地坪漆导致历史视觉特征点匹配率跌破 40%", "action": "提示人工接管完成单次路线重扫以刷新本地语义地图"},
    {"id": "DTC-OTA-19", "subsys": "整车OTA网关", "symptom": "夜间静默升级前检测到低压 12V 蓄电池电量仅 58%，暂停刷写", "action": "唤醒 DC-DC 由高压电池补电至 85% 以上后再重启升级"},
    {"id": "DTC-EBD-20", "subsys": "电子制动助力iBooster", "symptom": "湿滑冰雪路面紧急制动时 ABS 介入频次飙升，动能回收自动退出", "action": "保持液压制动力线性分配并延长前车安全跟车时距"},
)

# >= 18 authentic vehicle owner's manual chapters & road traffic regulation sections
AD_MANUAL_AND_LAW_SECTIONS: tuple[dict[str, str], ...] = (
    {"code": "MAN-01", "title": "高速领航辅助（Highway NOA）接管边界与驾驶员责任", "body": "高速领航辅助属于 L2 级组合驾驶辅助功能，仅适用于封闭式高速公路及城市快速路。遇到施工锥桶侵占车道、无标线收费广场、静止故障异形车辆或极端暴雨团雾时，系统将提前通过声光与方向盘震动发出接管请求，驾驶员须全程目视前方并随时准备接管转向与制动。"},
    {"code": "MAN-02", "title": "城区车道巡航（Urban LCC）路口通行与礼让规范", "body": "城区无保护左转及人车混行路口中，系统结合前视主摄与周视环视摄像头识别信号灯倒计时、非机动车轨迹及斑马线行人意图。当横向穿行电动自行车加速度异常或视线被大型公交车遮挡时，车辆将主动采取防御性减速策略，必要时平稳刹停礼让。"},
    {"code": "MAN-03", "title": "自动泊车（APA/RPA/AVP）物理尺寸与坡度限制", "body": "自动泊车系统支持垂直、水平及斜列车位识别，要求单侧有效余量不低于 35 厘米且地面坡度不超过 8%。地下车库环氧地坪积水镜面反射、悬浮式限位杆或机械立体升降车位属于功能边界场景，应由驾驶员人工控速完成入库。"},
    {"code": "MAN-04", "title": "磷酸铁锂与三元锂动力电池冬季预热及 SOC 校准", "body": "环境温度低于 0°C 时建议通过导航关联超充站触发电池主动预热，将电芯温度抬升至 20°C–30°C 区间以显著缩短直流快充时间。磷酸铁锂电池每两周建议至少完成一次交流慢充至 100% 以消除电压平台区带来的 SOC 估算漂移。"},
    {"code": "MAN-05", "title": "轮胎胎压管理、季节换位与 TPMS 传感器重学习", "body": "冷胎标准胎压应保持在 2.5 bar 左右，满载长途高速行驶时后轮可上调至 2.7 bar 以降低胎壁形变温升。每行驶 10,000 公里建议执行前后交叉换位，换胎或补胎后在 30km/h 以上匀速行驶 10 分钟即可完成 TPMS 传感器位置自动重学习。"},
    {"code": "MAN-06", "title": "高压系统涉水防护与碰撞断电安全机制", "body": "整车动力电池包与高压连接器满足 IP68 防尘防水等级，短时涉水深度不得超过轮毂中心线（约 350mm）且车速应控制在 10km/h 以内。发生中重度碰撞触发气囊展开时，PyroFuse 高压烟火保险将在 5 毫秒内物理切断母线回路确保救援安全。"},
    {"code": "MAN-07", "title": "整车静默 OTA 升级前置条件与异常回滚", "body": "发起整车域控固件 OTA 前须确认车辆处于 P 档驻车、动力电池剩余电量高于 30%、低压 12V 蓄电池健康电压高于 12.4V 且未连接直流快充枪。若刷写过程发生校验异常，A/B 双分区引导程序将自动回滚至上一稳定版本不影响基础行驶。"},
    {"code": "MAN-08", "title": "儿童安全座椅 ISOFIX 锚点与副驾气囊联锁规则", "body": "12 周岁以下儿童严禁乘坐前排，安装反向婴儿提篮时务必固定于后排左右 ISOFIX 刚性接口并扣紧上拉带。如需临时在前排安置儿童座椅，必须先在车机安全菜单手动关闭副驾正面安全气囊并核对顶棚状态指示灯常亮。"},
    {"code": "MAN-09", "title": "断电应急机械开门拉手与破窗逃生位置", "body": "当极端事故导致 12V 低压供电中断、电动隐藏门把手无法弹出时，前排乘员可拉动门板储物格前端的机械应急拉索一次解锁开门；后排乘员揭开门板底部橡胶垫即可拉动机械拉环。安全锤应固定于中控扶手箱醒目位置并避开夹层玻璃中心。"},
    {"code": "MAN-10", "title": "高速公路隧道群灯光切换、变道禁令与跟车距", "body": "驶入高速公路隧道前 100 米必须开启近光灯与示廓灯，严禁开启远光灯致对向或前车后视镜炫目。隧道内部绝大多数标线为白色实线，严格禁止违法变道超车；限速 80km/h 时应保持至少 80 米以上纵向跟车距离以应对突发急刹。"},
    {"code": "MAN-11", "title": "冰雪低附着路面脱困、雪地模式与制动策略", "body": "进入压实冰雪或结冰桥面时应开启雪地驾驶模式，系统将平缓化加速踏板曲线、限制单踏板强动能回收并提前介入 TCS 牵引力控制。冰雪下坡严禁空档滑行或猛打方向，应以点刹配合低强度回收平稳控速防止侧滑甩尾。"},
    {"code": "MAN-12", "title": "哨兵模式能耗预算、隐私脱敏与本地循环存储", "body": "离车开启哨兵模式后，四路环视摄像头与毫米波雷达将按低功耗轮询监测周边 1.5 米内异常贴近或车身震动。每小时典型耗电约 0.8–1.2 kWh，当剩余电量低于设定阈值（默认 20%）自动退出；录制视频本地加密存储且人脸车牌默认打码。"},
    {"code": "MAN-13", "title": "超充热管理协同、功率动态分配与枪锁应急解锁", "body": "800V 碳化硅高压平台在 10%–80% 区间可实现高倍率恒流快充，当电芯最高温度超过 48°C 时压缩机将优先为电池直冷降温。若充电结束电子锁异常卡滞，可在后备箱左侧检修盖板内拉动红色机械应急拉线手动解锁充电枪。"},
    {"code": "MAN-14", "title": "多音区离线与云端混合语音交互隐私边界", "body": "座舱四音区拾音阵列区分主驾、副驾及后排左右声源，涉及行车安全类指令（如驾驶模式、灯光、智驾设定）仅响应主驾指令并拒绝后排误触发。车内视觉 DMS 与座舱摄像头提供物理遮挡开关，未授权时严禁向云端上传乘员生物特征。"},
    {"code": "MAN-15", "title": "长下坡制动热衰减预防与避险车道使用准则", "body": "山区连续 10 公里以上长下坡路段应启用中高档动能回收辅助恒速，避免持续轻踩液压制动导致刹车盘过热衰退。若发生制动力明显下降或踏板行程变软，须立即开启双闪、连续鸣笛并果断驶入右侧碎石避险车道强行减速。"},
    {"code": "MAN-16", "title": "车路协同 V2X 盲区预警与特种车辆让行规范", "body": "收到云端或路侧 RSU 广播的救护车/消防车优先通行预警、前方多车事故或团雾封路通告时，座舱将提前 800 米在 AR-HUD 高亮提示并规划避让车道。依据道路交通安全法，遇执行紧急任务的特种车辆必须减速靠右让行。"},
    {"code": "MAN-17", "title": "拖车救援平板装运要求与牵引模式设置", "body": "四驱双电机纯电车型严禁两轮着地拖拽，以免永磁同步电机反电动势击穿逆变器或烧毁电驱总成。发生无法行驶故障时须在车机开启“拖车模式”释放电子驻车制动，并使用四轮完全离地的专业平板清障车装运。"},
    {"code": "MAN-18", "title": "行车数据记录仪（EDR）触发事件与合规调取", "body": "事件数据记录系统在检测到纵向或横向速度变化超过 8km/h、气囊展开或主动紧急制动 AEB 满负荷介入时，自动冻结事故前 5 秒至后 0.5 秒的车速、踏板开度、方向盘转角及智驾状态，供事故责任司法鉴定合规调取。"},
)

# >= 24 fleet multi-tenant profiles & V2X sudden traffic warning scenarios
AD_FLEET_TENANTS: tuple[dict[str, str], ...] = (
    {"tenant_id": "fleet-sh-robotaxi-01", "org": "浦东智行无人出租车队", "region": "上海浦东金桥-张江", "alert": "世纪大道施工占道致最右侧两车道临时封闭 600 米"},
    {"tenant_id": "fleet-bj-airport-02", "org": "首都机场快线商务车队", "region": "北京首都高速-望京", "alert": "温榆河大桥北向发生三车追尾致快车道缓行 4.2 公里"},
    {"tenant_id": "fleet-sz-bay-03", "org": "前海湾自动驾驶通勤编队", "region": "深圳南山-前海自贸区", "alert": "滨海大道东行暴雨积水超 18 厘米，建议绕行北环高架"},
    {"tenant_id": "fleet-gz-port-04", "org": "南沙港智能集卡编队", "region": "广州南沙港区-虎门", "alert": "跨江大桥实测瞬时横风 9 级，大箱集卡限速降至 60km/h"},
    {"tenant_id": "fleet-hz-ecom-05", "org": "钱塘云仓冷链配送车队", "region": "杭州萧山-滨江", "alert": "秋石高架半山隧道北口货车故障抛锚占行车道"},
    {"tenant_id": "fleet-cd-ring-06", "org": "天府高新网约专车车队", "region": "成都高新区-双流机场", "alert": "绕城高速成雅立交匝道发生货物散落，清理预计 25 分钟"},
    {"tenant_id": "fleet-cq-hill-07", "org": "两江山地智驾试乘车队", "region": "重庆渝北-黄桷湾", "alert": "真武山隧道内救护车鸣笛通行，请沿线车辆靠右避让"},
    {"tenant_id": "fleet-su-park-08", "org": "苏州工业园区接驳车队", "region": "苏州独墅湖-金鸡湖", "alert": "独墅湖隧道东向早高峰潮汐流量达饱和阈值 95%"},
    {"tenant_id": "fleet-nj-river-09", "org": "江北新区过江快巴车队", "region": "南京建邺-江北新区", "alert": "应天大街隧道江北收费广场 ETC 3 号道抬杆检修"},
    {"tenant_id": "fleet-wh-opt-10", "org": "光谷自动驾驶示范车队", "region": "武汉东湖高新-光谷", "alert": "高新大道有轨电车路口信号配时临时切入防汛应急方案"},
    {"tenant_id": "fleet-xa-hub-11", "org": "曲江文旅新能源接驳车队", "region": "西安曲江-咸阳机场", "alert": "绕城高速南段春季浮尘能见度不足 120 米，开启雾灯编队"},
    {"tenant_id": "fleet-tj-eco-12", "org": "中新生态城无人微循环车队", "region": "天津滨海新区", "alert": "海滨大道跨河桥面清晨局部结霜，提醒提前拉大跟车距"},
    {"tenant_id": "fleet-hf-ev-13", "org": "滨湖新能源研发测试车队", "region": "合肥包河-高新区", "alert": "金寨路高架南向汇入辅道发生非机动车逆行预警"},
    {"tenant_id": "fleet-cs-xi-14", "org": "湘江智能网联公交车队", "region": "长沙岳麓-梅溪湖", "alert": "梅溪湖路学区放学时段启用 30km/h 弹性限速保护"},
    {"tenant_id": "fleet-qd-bay-15", "org": "胶州湾跨海物流专线车队", "region": "青岛黄岛-红岛", "alert": "胶州湾大桥突发海雾封控中段，改走胶州湾海底隧道"},
    {"tenant_id": "fleet-nb-port-16", "org": "北仑港绿色重卡运输车队", "region": "宁波北仑-舟山", "alert": "金塘大桥主塔区阵风增强，大型厢式车辆禁止超车"},
    {"tenant_id": "fleet-xm-island-17", "org": "鹭岛观光智驾专线车队", "region": "厦门思明-环岛路", "alert": "演武大桥马拉松赛事临时交通管制，提前 2 公里分流"},
    {"tenant_id": "fleet-zz-hub-18", "org": "航空港无人货运干线车队", "region": "郑州郑东-航空港", "alert": "京广快速路北向路面沥青铣刨施工，左侧两车道收窄"},
    {"tenant_id": "fleet-sy-ice-19", "org": "沈大冰雪极寒测试车队", "region": "沈阳浑南-苏家屯", "alert": "沈大高速全线降中雪，路面附着系数降至 0.22 触发低附着策略"},
    {"tenant_id": "fleet-km-mtn-20", "org": "滇中高原旅游专车车队", "region": "昆明呈贡-元江", "alert": "昆磨高速元江长下坡路段重卡制动起烟靠边，注意右侧避让"},
    {"tenant_id": "fleet-wx-iot-21", "org": "太湖车联网协同示范车队", "region": "无锡经开-太湖新城", "alert": "蠡湖大道绿波带车速引导区间调整为 52–58 km/h"},
    {"tenant_id": "fleet-jn-metro-22", "org": "济南起步区智驾通勤车队", "region": "济南历下-新旧动能区", "alert": "黄河凤凰大桥南引桥大雾预警，启用 V2X 盲区协同提醒"},
    {"tenant_id": "fleet-fz-coast-23", "org": "滨海新城数字交通车队", "region": "福州长乐-鼓楼", "alert": "台风外围阵风夹带折断树枝散落滨海快速路应急车道"},
    {"tenant_id": "fleet-gy-tunnel-24", "org": "黔中大数据物流示范车队", "region": "贵阳观山湖-贵安", "alert": "喀斯特山区隧道群突发凝冻预警，高架桥撒布融雪剂作业中"},
)

NUSCENES_MINI_URL = "https://www.nuscenes.org/data/v1.0-mini.tgz"
NUSCENES_MINI_MIRROR_URL = "https://d36yt3mvayqw5m.cloudfront.net/public/v1.0/v1.0-mini.tgz"
NUSCENES_MINI_BYTES = 4_168_148_189

@dataclass(frozen=True)
class VisionFrameBundle:
    """One synchronized multi-camera visual bundle (e.g. 4-cam surround view)."""

    bundle_id: str
    vision_data_source: str
    image_uris: tuple[str, ...]
    # Tuple of (cam_id, rel_path, sha256_hex, byte_size) — immutable & hashable
    frame_refs: tuple[tuple[str, str, str, int], ...]
    scene_hint: str = ""


def parse_resolution(res_str: str) -> tuple[int, int]:
    """Parse `WIDTHxHEIGHT` resolution string (e.g. '1280x720') into `(width, height)`."""
    m = re.fullmatch(r"\s*(\d+)\s*[xX]\s*(\d+)\s*", str(res_str))
    if not m:
        raise ValueError(f"Invalid resolution {res_str!r}; expected WIDTHxHEIGHT (e.g. '1280x720')")
    w, h = int(m.group(1)), int(m.group(2))
    if w < 16 or h < 16 or w > 4096 or h > 4096:
        raise ValueError(f"Resolution out of supported range [16..4096]: {w}x{h}")
    return w, h


def _detect_image_mime(raw: bytes, path: Path) -> str:
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if raw.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return "image/webp"
    ext = path.suffix.lower()
    if ext == ".png":
        return "image/png"
    if ext == ".webp":
        return "image/webp"
    return "image/jpeg"


def _file_to_data_uri(path: Path, root: Path) -> tuple[str, str, str, int]:
    raw = path.read_bytes()
    if not raw:
        raise ValueError(f"Empty image file: {path}")
    sha = hashlib.sha256(raw).hexdigest()
    mime = _detect_image_mime(raw, path)
    uri = f"data:{mime};base64," + base64.b64encode(raw).decode("ascii")
    try:
        rel = str(path.resolve().relative_to(root.resolve())).replace("\\", "/")
    except ValueError:
        rel = path.name
    return uri, rel, sha, len(raw)


def _nuscenes_ts_key(path: Path) -> str:
    """Extract numeric timestamp key from nuScenes filename `...__CAM_FRONT__1532402927612460.jpg`."""
    m = re.search(r"(\d{10,})", path.stem)
    return m.group(1) if m else path.name


def load_nuscenes_multicam_bundles(
    dataset_dir: str | Path,
    *,
    num_cams: int = 4,
    max_bundles: int = 256,
) -> list[VisionFrameBundle]:
    """Load synchronized real multi-camera keyframes from a nuScenes directory.

    Detects `<dataset_dir>/samples/CAM_{FRONT,FRONT_LEFT,FRONT_RIGHT,BACK}` (and
    `CAM_BACK_LEFT`/`CAM_BACK_RIGHT` when `num_cams > 4`). Reads raw JPEG/PNG bytes
    preserving exact image entropy and byte size, and records relative paths & SHA-256.
    """
    root = Path(dataset_dir)
    samples_dir = root / "samples" if (root / "samples").is_dir() else root
    cam_names = NUSCENES_DEFAULT_CAMS[:num_cams] if num_cams <= 4 else NUSCENES_ALL_CAMS[:num_cams]
    per_cam_files: dict[str, list[Path]] = {}
    for cam in cam_names:
        cdir = samples_dir / cam
        if not cdir.is_dir():
            return []
        imgs = sorted(
            (p for p in cdir.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_EXTS),
            key=_nuscenes_ts_key,
        )
        if not imgs:
            return []
        per_cam_files[cam] = imgs

    bundle_count = min(max_bundles, min(len(v) for v in per_cam_files.values()))
    bundles: list[VisionFrameBundle] = []
    for idx in range(bundle_count):
        uris: list[str] = []
        refs: list[tuple[str, str, str, int]] = []
        for cam in cam_names:
            fpath = per_cam_files[cam][idx]
            uri, rel, sha, nbytes = _file_to_data_uri(fpath, root)
            uris.append(uri)
            refs.append((cam, rel, sha, nbytes))
        ts_hint = _nuscenes_ts_key(per_cam_files[cam_names[0]][idx])
        bundles.append(
            VisionFrameBundle(
                bundle_id=f"nuscenes_{idx:04d}_{ts_hint}",
                vision_data_source=VISION_SOURCE_REAL_NUSCENES,
                image_uris=tuple(uris),
                frame_refs=tuple(refs),
                scene_hint=f"nuScenes synchronized {len(cam_names)}-cam keyframe #{idx} (ts={ts_hint})",
            )
        )
    return bundles


def load_real_vision_dataset(
    vision_dataset_dir: str | Path,
    *,
    num_cams: int = 4,
    max_bundles: int = 256,
) -> tuple[str, list[VisionFrameBundle]]:
    """Load real multi-camera visual frames from nuScenes, JSONL manifest, or image dir."""
    target = Path(vision_dataset_dir)
    if not target.exists():
        raise FileNotFoundError(f"Vision dataset path does not exist: {vision_dataset_dir}")
    cams = max(1, int(num_cams))

    if target.is_dir() and (target / "ad6_vision_manifest.json").is_file():
        target = target / "ad6_vision_manifest.json"

    if target.is_file() and target.suffix.lower() == ".json":
        obj = json.loads(target.read_text(encoding="utf-8"))
        base_dir = target.parent
        source_kind = str(obj.get("vision_data_source") or VISION_SOURCE_REAL_DIR)
        if source_kind not in (VISION_SOURCE_REAL_PANDASET, VISION_SOURCE_REAL_NUSCENES, VISION_SOURCE_REAL_DIR):
            source_kind = VISION_SOURCE_REAL_DIR
        bundles = []
        for idx, b_obj in enumerate(obj.get("bundles") or []):
            if len(bundles) >= max_bundles:
                break
            frames = (b_obj.get("frames") or [])[:cams]
            if not frames:
                continue
            uris, refs = [], []
            for c_i, f_item in enumerate(frames):
                rel_p = str(f_item.get("rel_path") or "")
                fp = Path(rel_p) if Path(rel_p).is_absolute() else (base_dir / rel_p)
                if not fp.is_file():
                    raise FileNotFoundError(f"Manifest image missing: {rel_p}")
                uri, rel, sha, nbytes = _file_to_data_uri(fp, base_dir)
                cam_id = str(f_item.get("cam_id") or (NUSCENES_ALL_CAMS[c_i] if c_i < len(NUSCENES_ALL_CAMS) else f"CAM_{c_i}"))
                uris.append(uri)
                refs.append((cam_id, rel, sha, nbytes))
            bundles.append(
                VisionFrameBundle(
                    bundle_id=str(b_obj.get("bundle_id") or f"manifest_json_{idx:04d}"),
                    vision_data_source=source_kind,
                    image_uris=tuple(uris),
                    frame_refs=tuple(refs),
                    scene_hint=str(b_obj.get("scene_hint") or ""),
                )
            )
        if not bundles:
            raise ValueError(f"No valid multi-camera bundles found in JSON manifest: {vision_dataset_dir}")
        return source_kind, bundles

    if target.is_file() and target.suffix.lower() == ".jsonl":
        bundles: list[VisionFrameBundle] = []
        source_kind = VISION_SOURCE_REAL_DIR
        base_dir = target.parent
        for idx, raw_line in enumerate(target.read_text(encoding="utf-8").splitlines()):
            if len(bundles) >= max_bundles:
                break
            line = raw_line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if str(obj.get("dataset", "")).lower().startswith("nuscenes"):
                source_kind = VISION_SOURCE_REAL_NUSCENES
            img_entries = obj.get("images") or []
            if isinstance(obj.get("cams"), dict):
                img_entries = [obj["cams"][k] for k in NUSCENES_ALL_CAMS if k in obj["cams"]]
            selected = [str(p) for p in img_entries[:cams]]
            if not selected:
                continue
            uris, refs = [], []
            for c_i, rel_p in enumerate(selected):
                fp = Path(rel_p) if Path(rel_p).is_absolute() else (base_dir / rel_p)
                if not fp.is_file():
                    raise FileNotFoundError(f"Manifest image missing: {rel_p}")
                if "CAM_FRONT" in rel_p or "CAM_BACK" in rel_p:
                    source_kind = VISION_SOURCE_REAL_NUSCENES
                uri, rel, sha, nbytes = _file_to_data_uri(fp, base_dir)
                cam_id = NUSCENES_ALL_CAMS[c_i] if c_i < len(NUSCENES_ALL_CAMS) else f"CAM_{c_i}"
                uris.append(uri)
                refs.append((cam_id, rel, sha, nbytes))
            bundles.append(
                VisionFrameBundle(
                    bundle_id=str(obj.get("id") or f"manifest_{idx:04d}"),
                    vision_data_source=source_kind,
                    image_uris=tuple(uris),
                    frame_refs=tuple(refs),
                    scene_hint=str(obj.get("prompt") or obj.get("question") or ""),
                )
            )
        if not bundles:
            raise ValueError(f"No valid multi-camera entries found in manifest: {vision_dataset_dir}")
        return source_kind, bundles

    # Prefer native nuScenes synchronized multi-camera layout
    nus = load_nuscenes_multicam_bundles(target, num_cams=cams, max_bundles=max_bundles)
    if nus:
        return VISION_SOURCE_REAL_NUSCENES, nus

    # Fallback: generic real image directory (flat or nested) grouped deterministically
    imgs = sorted(p for p in target.rglob("*") if p.is_file() and p.suffix.lower() in _IMAGE_EXTS)
    if len(imgs) < cams:
        raise ValueError(
            f"Real image directory {vision_dataset_dir} has only {len(imgs)} images (< required {cams} cams). "
            f"For nuScenes v1.0-mini, ensure samples/CAM_FRONT, CAM_FRONT_LEFT, CAM_FRONT_RIGHT, CAM_BACK exist."
        )
    bundles = []
    num_groups = min(max_bundles, len(imgs) // cams)
    for g_idx in range(num_groups):
        uris, refs = [], []
        for c_i in range(cams):
            fp = imgs[g_idx * cams + c_i]
            uri, rel, sha, nbytes = _file_to_data_uri(fp, target)
            cam_id = NUSCENES_ALL_CAMS[c_i] if c_i < len(NUSCENES_ALL_CAMS) else f"CAM_{c_i}"
            uris.append(uri)
            refs.append((cam_id, rel, sha, nbytes))
        bundles.append(
            VisionFrameBundle(
                bundle_id=f"realdir_{g_idx:04d}",
                vision_data_source=VISION_SOURCE_REAL_DIR,
                image_uris=tuple(uris),
                frame_refs=tuple(refs),
                scene_hint=f"real image bundle #{g_idx}",
            )
        )
    return VISION_SOURCE_REAL_DIR, bundles


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(tag + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)


def _render_synthetic_cam_png_bytes(
    *,
    width: int,
    height: int,
    req_idx: int,
    cam_idx: int,
    salt: str = "",
) -> bytes:
    """Fast row-vectorized RGB PNG generator (pure stdlib, CI unit-test ONLY)."""
    seed_bytes = hashlib.sha256(f"ad6-ut:{salt}:{req_idx}:{cam_idx}:{width}x{height}".encode("utf-8")).digest()
    rng = random.Random(int.from_bytes(seed_bytes[:8], "big"))
    sky_r = 20 + (seed_bytes[8] % 90)
    sky_g = 35 + (seed_bytes[9] % 100)
    sky_b = 75 + (seed_bytes[10] % 130)
    road_base = 34 + (seed_bytes[11] % 48)
    horizon = max(4, height // 3 + (cam_idx % 3) * max(1, height // 24))
    lane_color = bytes((235 - cam_idx * 12, 210 - (req_idx % 4) * 15, 36 + cam_idx * 18))
    obs_color = bytes((180 + (seed_bytes[12] % 70), 30 + (seed_bytes[13] % 90), 40 + (seed_bytes[14] % 120)))
    obs_x0 = rng.randint(max(1, width // 8), max(2, width - max(6, width // 5)))
    obs_w = max(4, min(width - obs_x0 - 1, width // 10 + (seed_bytes[15] % max(2, width // 12))))
    obs_y0 = min(height - 4, horizon + max(2, height // 14))
    obs_y1 = min(height - 1, obs_y0 + max(4, height // 6))
    beacon_rgb = bytes((seed_bytes[16], seed_bytes[17], seed_bytes[18]))
    beacon_rgb2 = bytes((seed_bytes[19], seed_bytes[20], seed_bytes[21]))

    row_len = width * 3
    raw_rows = bytearray((row_len + 1) * height)
    stride = row_len + 1
    lane_w = max(1, width // 160)
    for y in range(height):
        base_off = y * stride
        raw_rows[base_off] = 0
        if y < horizon:
            r = (sky_r + (y * 50) // max(1, horizon)) & 0xFF
            g = (sky_g + (y * 40) // max(1, horizon)) & 0xFF
            b = (sky_b + (y * 30) // max(1, horizon)) & 0xFF
            line = bytes((r, g, b)) * width
            raw_rows[base_off + 1 : base_off + stride] = line
        else:
            dy = y - horizon
            rv = min(230, road_base + (dy * 45) // max(1, height - horizon))
            tile = bytes((rv, rv, min(255, rv + 7), max(0, rv - 4), rv, min(255, rv + 4)))
            line = bytearray((tile * (width // 2 + 1))[:row_len])
            # Camera-specific perspective lane/curb stripes
            if cam_idx % 4 == 0:
                ll = max(2, width // 2 - (dy * width) // max(1, height * 2))
                lr = min(width - 3, width // 2 + (dy * width) // max(1, height * 2))
            elif cam_idx % 4 == 1:
                ll = max(2, width // 4 + (dy * width) // max(1, height * 4))
                lr = min(width - 3, width - max(4, width // 10))
            elif cam_idx % 4 == 2:
                ll = max(2, width // 10)
                lr = min(width - 3, (width * 3) // 4 - (dy * width) // max(1, height * 4))
            else:
                ll = max(2, width // 3 - (dy * width) // max(1, height * 5))
                lr = min(width - 3, (width * 2) // 3 + (dy * width) // max(1, height * 5))
            for lx in (ll, lr):
                x_s = max(0, lx - lane_w)
                x_e = min(width, lx + lane_w + 1)
                line[x_s * 3 : x_e * 3] = lane_color * (x_e - x_s)
            if obs_y0 <= y <= obs_y1:
                line[obs_x0 * 3 : (obs_x0 + obs_w) * 3] = obs_color * obs_w
            raw_rows[base_off + 1 : base_off + stride] = line
        if y < min(4, height):
            bw = min(width, 4)
            raw_rows[base_off + 1 : base_off + 1 + bw * 3] = (beacon_rgb if y % 2 == 0 else beacon_rgb2) * bw

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", zlib.compress(bytes(raw_rows), level=1))
        + _png_chunk(b"IEND", b"")
    )


def make_multicam_720p_png_uris(
    *,
    req_idx: int = 0,
    num_cams: int = 4,
    width: int = 1280,
    height: int = 720,
    salt: str = "",
) -> list[str]:
    """Generate unique deterministic multi-camera PNG Data URIs (CI unit-test ONLY).

    Formal AD-6 evaluations MUST use real multi-camera datasets via `--vision-dataset-dir`
    (`real_nuscenes` / `real_dir`) and NEVER synthetic geometric images.
    """
    uris: list[str] = []
    for c_idx in range(max(1, int(num_cams))):
        png_bytes = _render_synthetic_cam_png_bytes(
            width=width, height=height, req_idx=req_idx, cam_idx=c_idx, salt=salt
        )
        uris.append("data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii"))
    return uris


def make_synthetic_vision_bundle(
    *,
    req_idx: int,
    num_cams: int = 4,
    width: int = 1280,
    height: int = 720,
    salt: str = "",
) -> VisionFrameBundle:
    """Create one synthetic VisionFrameBundle tagged `synthetic_ut_only` (CI UT ONLY)."""
    uris: list[str] = []
    refs: list[tuple[str, str, str, int]] = []
    for c_idx in range(max(1, int(num_cams))):
        png_bytes = _render_synthetic_cam_png_bytes(
            width=width, height=height, req_idx=req_idx, cam_idx=c_idx, salt=salt
        )
        sha = hashlib.sha256(png_bytes).hexdigest()
        cam_id = NUSCENES_ALL_CAMS[c_idx] if c_idx < len(NUSCENES_ALL_CAMS) else f"CAM_{c_idx}"
        uris.append("data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii"))
        refs.append((cam_id, f"synthetic_ut/{cam_id}_{req_idx:04d}_{width}x{height}.png", sha, len(png_bytes)))
    return VisionFrameBundle(
        bundle_id=f"synthetic_ut_{req_idx:04d}",
        vision_data_source=VISION_SOURCE_SYNTHETIC_UT,
        image_uris=tuple(uris),
        frame_refs=tuple(refs),
        scene_hint=f"synthetic_ut_only {num_cams}-cam {width}x{height}",
    )


def resolve_ad6_vision_source(
    *,
    vision_dataset_dir: str | Path | None = None,
    allow_synthetic_vision: bool = False,
    num_cams: int = 4,
    max_bundles: int = 256,
) -> tuple[str, list[VisionFrameBundle]]:
    """Enforce hard anti-fake vision gate for AD-6 `ad_3_vision_cockpit`.

    Formal runs MUST supply `vision_dataset_dir` (real nuScenes / real image dir /
    JSONL manifest). Refuses to run if neither `vision_dataset_dir` nor explicit
    `allow_synthetic_vision=True` (CI unit-test only) is provided.
    """
    if vision_dataset_dir:
        return load_real_vision_dataset(
            vision_dataset_dir, num_cams=num_cams, max_bundles=max_bundles
        )
    if allow_synthetic_vision:
        return VISION_SOURCE_SYNTHETIC_UT, []
    raise ValueError(
        "AD-6 `ad_3_vision_cockpit` refuses to run with synthetic placeholder images by default. "
        "Provide an authoritative real multi-camera dataset via `--vision-dataset-dir <dir>` "
        f"(e.g. nuScenes v1.0-mini from {NUSCENES_MINI_URL} with samples/CAM_FRONT, "
        "CAM_FRONT_LEFT, CAM_FRONT_RIGHT, CAM_BACK). "
        "Pass `--allow-synthetic-vision` ONLY for zero-NPU CI unit tests (tagged `synthetic_ut_only` "
        "and rejected by `verify_submission`)."
    )


def load_real_text_dataset(
    text_dataset_dir: str | Path,
    *,
    limit: int = 1024,
) -> list[str]:
    """Load real driving/cockpit text QA prompts from DriveLM JSON, JSONL, or JSON files."""
    target = Path(text_dataset_dir)
    if not target.exists():
        raise FileNotFoundError(f"Text dataset path does not exist: {text_dataset_dir}")
    files = [target] if target.is_file() else sorted(
        p for p in target.rglob("*") if p.is_file() and p.suffix.lower() in (".json", ".jsonl")
    )
    prompts: list[str] = []

    def _collect(obj: Any) -> None:
        if len(prompts) >= limit:
            return
        if isinstance(obj, str) and len(obj.strip()) >= 12:
            prompts.append(obj.strip())
        elif isinstance(obj, list):
            for item in obj:
                _collect(item)
                if len(prompts) >= limit:
                    return
        elif isinstance(obj, dict):
            for k in ("question", "prompt", "Q", "user_query", "instruction"):
                v = obj.get(k)
                if isinstance(v, str) and len(v.strip()) >= 12:
                    prompts.append(v.strip())
                    if len(prompts) >= limit:
                        return
            for k in ("QA", "qa", "key_frames", "conversations", "samples", "data"):
                if k in obj:
                    _collect(obj[k])
                    if len(prompts) >= limit:
                        return
            # DriveLM nested scene -> frame -> QA dict structure
            if not any(k in obj for k in ("question", "prompt", "Q", "QA", "conversations")):
                for v in obj.values():
                    if isinstance(v, (dict, list)):
                        _collect(v)
                        if len(prompts) >= limit:
                            return

    for fp in files:
        if len(prompts) >= limit:
            break
        if fp.suffix.lower() == ".jsonl":
            for raw in fp.read_text(encoding="utf-8").splitlines():
                raw = raw.strip()
                if raw:
                    _collect(json.loads(raw))
                    if len(prompts) >= limit:
                        break
        else:
            _collect(json.loads(fp.read_text(encoding="utf-8")))
    return prompts[:limit]


def _estimate_tokens(text: str) -> int:
    """BPE-calibrated token estimator for mixed Chinese/English JSON automotive prompts."""
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    other = len(text) - cjk
    return max(1, int(cjk * 0.72 + other * 0.28))


_VEHICLE_MODELS: tuple[str, ...] = (
    "星途智驾纯电SUV-800V", "领航旗舰增程MPV", "极光运动轿跑GT",
    "途悦城市跨界纯电", "磐石全尺寸六座SUV", "风驰紧凑级通勤轿车",
    "远征长续航猎装车", "智汇无人微循环接驳车",
)
_PASSENGER_SPEAKERS: tuple[str, ...] = (
    "主驾语音区", "副驾语音区", "二排左侧语音区", "二排右侧语音区",
    "中控触屏快捷指令", "车机云端日程触发器", "方向盘按键语音唤醒",
)
_CMD_OPENINGS: tuple[str, ...] = (
    "驾驶员实时指令", "座舱多音区请求", "行车途中快捷控车", "车端语音转写任务",
    "云端车控编排请求", "智驾座舱联动调用", "实时导航与舒适控制", "乘员舱场景切换",
    "高架通行联动请求", "高速巡航车控输入", "地库泊车准备指令", "充电与热管理请求",
)
_LONG_GEN_GOALS: tuple[str, ...] = (
    "请以专业车机语音播报风格分段给出故障原因排查清单、安全降级操作与到店维保建议。",
    "请输出完整的沿途行车安全简报、变道策略要点、补能站点衔接方案与恶劣天气处置步骤。",
    "请结合车辆动力学、感知边界与交规条款，给出结构化决策说明与驾驶员接管核对表。",
    "请按时间轴生成驾驶行为复盘、能耗分布评估、舒适性优化建议及下次行程预检清单。",
)
_VISION_QUESTIONS: tuple[str, ...] = (
    "结合四路环视实拍画面，判断前方及两侧盲区是否存在加塞车辆、施工锥桶或穿行行人，并给出变道/减速建议。",
    "分析当前前视、左前、右前与后视摄像头关键帧中的车道标线、限速标志与邻道大车相对位置，评估 NOA 持续居中安全性。",
    "识别四向环视画面内的可行驶空间、路缘石距离与后方快速逼近目标，判断是否具备向右安全并线进入匝道的条件。",
    "核查环视多摄画面中的雨雾反光、遮挡盲区与路口非机动车动态，输出面向驾驶员的一句话风险播报与防碰撞动作。",
    "依据四路摄像头同步帧评估当前泊车或低速汇入环境的障碍物分布，说明应优先礼让的交通参与者及转向余量。",
    "综合前后左右四路视觉信息，指出最需要驾驶员重点关注的高风险目标方位、估计距离与建议控速区间。",
)


def _format_tool_schema_subset(tools: list[dict[str, Any]]) -> str:
    return json.dumps(tools, ensure_ascii=False, separators=(",", ":"))


def _build_diverse_long_automotive_doc(
    rng: random.Random,
    *,
    target_tokens: int,
    doc_tag: str,
    seed_offset: int,
) -> str:
    """Assemble a genuinely diverse, non-repetitive manual + CAN/NOA driving-log corpus."""
    parts: list[str] = [
        f"[AD6-DOC:{doc_tag}] 整车用户手册、交规摘要与多路段 CAN/NOA 实时行车复盘档案\n"
    ]
    # Permute all 18 manual chapters first
    man_order = list(range(len(AD_MANUAL_AND_LAW_SECTIONS)))
    rng.shuffle(man_order)
    cur_toks = _estimate_tokens(parts[0])
    for m_idx in man_order:
        if cur_toks >= target_tokens:
            break
        sec = AD_MANUAL_AND_LAW_SECTIONS[m_idx]
        road = AD_CITIES_AND_ROADS[(m_idx + seed_offset) % len(AD_CITIES_AND_ROADS)]
        wx = AD_WEATHER_LIGHTING[(m_idx * 3 + seed_offset) % len(AD_WEATHER_LIGHTING)]
        dtc = AD_TROUBLESHOOTING_CASES[(m_idx * 5 + seed_offset) % len(AD_TROUBLESHOOTING_CASES)]
        block = (
            f"### {sec['code']} · {sec['title']}（适用参考：{road['city']}{road['road']}）\n"
            f"{sec['body']} 在「{wx['desc']}」（能见度约 {wx['vis_m']} 米）工况下，"
            f"需同步留意 {dtc['subsys']}（{dtc['id']}）：{dtc['symptom']}，建议执行：{dtc['action']}。\n"
        )
        parts.append(block)
        cur_toks += _estimate_tokens(block)

    # Append unique timestamped CAN/NOA driving-log records until reaching target_tokens
    event_idx = 0
    base_min = (seed_offset * 17) % 1200
    while cur_toks < target_tokens:
        r_info = AD_CITIES_AND_ROADS[(event_idx * 7 + seed_offset + rng.randint(0, 5)) % len(AD_CITIES_AND_ROADS)]
        w_info = AD_WEATHER_LIGHTING[(event_idx * 5 + seed_offset + rng.randint(0, 4)) % len(AD_WEATHER_LIGHTING)]
        d_info = AD_TROUBLESHOOTING_CASES[(event_idx * 3 + seed_offset + rng.randint(0, 6)) % len(AD_TROUBLESHOOTING_CASES)]
        t_info = AD_TOOL_SCHEMAS[(event_idx * 11 + seed_offset) % len(AD_TOOL_SCHEMAS)]
        fl_info = AD_FLEET_TENANTS[(event_idx * 13 + seed_offset) % len(AD_FLEET_TENANTS)]
        hh = ((base_min + event_idx * 3) // 60) % 24
        mm = (base_min + event_idx * 3) % 60
        ss = (event_idx * 19 + seed_offset) % 60
        spd = max(12, min(int(r_info["speed_limit"]), 22 + ((event_idx * 17 + seed_offset * 7) % 88)))
        soc = max(14, 94 - ((event_idx * 3 + seed_offset) % 72))
        steer = round(((event_idx * 29 + seed_offset * 13) % 120 - 60) * 0.25, 2)
        ttc = round(1.4 + ((event_idx * 11 + seed_offset) % 45) * 0.1, 1)
        rec = (
            f"[LOG-{doc_tag}-{event_idx:04d} {hh:02d}:{mm:02d}:{ss:02d}] "
            f"地点={r_info['city']}·{r_info['road']}({r_info['scene']}) | 气象={w_info['code']}({w_info['vis_m']}m) | "
            f"车速={spd}km/h 舵角={steer}deg 电量={soc}% TTC={ttc}s | "
            f"域控监控={d_info['id']}({d_info['subsys']}):{d_info['symptom']} | "
            f"关联车控={t_info['name']}({t_info['desc']}) | V2X通告[{fl_info['region']}]:{fl_info['alert']}。\n"
        )
        parts.append(rec)
        cur_toks += _estimate_tokens(rec)
        event_idx += 1
    return "".join(parts)


def _build_fleet_tenant_shared_prefix(
    rng: random.Random,
    *,
    tenant_idx: int,
    target_tokens: int,
    prefix_tag: str,
) -> str:
    """Build one multi-tenant fleet shared prefix (24 JSON tool schemas + V2X bulletins)."""
    tenant = AD_FLEET_TENANTS[tenant_idx % len(AD_FLEET_TENANTS)]
    tools_copy = list(AD_TOOL_SCHEMAS)
    rng.shuffle(tools_copy)
    header = (
        f"[FLEET-PREFIX:{prefix_tag}:{tenant['tenant_id']}] "
        f"租户={tenant['org']} | 运营片区={tenant['region']} | 核心突发预警={tenant['alert']}\n"
        f"可用车控 Function-Call 工具定义全集（24项）：{_format_tool_schema_subset(tools_copy)}\n"
    )
    body_need = max(256, int(target_tokens) - _estimate_tokens(header))
    doc = _build_diverse_long_automotive_doc(
        rng,
        target_tokens=body_need,
        doc_tag=f"{prefix_tag}-TENANT-{tenant_idx:02d}",
        seed_offset=tenant_idx * 41 + 7,
    )
    return header + doc


def _pick_real_text_or_fallback(real_texts: list[str] | None, idx: int, fallback: str) -> str:
    if real_texts:
        return real_texts[idx % len(real_texts)]
    return fallback


def build_ad6_subdataset_requests(
    sub_id: str,
    count: int,
    *,
    seed: int,
    prefix_tag: str = "MEAS",
    concurrency: int = 0,
    shuffle_seed: int | None = None,
    vision_dataset_dir: str | Path | None = None,
    text_dataset_dir: str | Path | None = None,
    allow_synthetic_vision: bool = False,
    vision_res: str = "1280x720",
    vision_cams: int = 4,
    preloaded_vision: tuple[str, list[VisionFrameBundle]] | None = None,
    preloaded_texts: list[str] | None = None,
) -> tuple[list[cc.CompositeRequest], str]:
    """Deterministically build authentic AD-6 automotive cloud serving requests.

    Returns `(requests, vision_data_source)` where `vision_data_source` is `"none"`
    for text-only subsets and one of `"real_nuscenes"`, `"real_dir"`, or
    `"synthetic_ut_only"` for `ad_3_vision_cockpit`.
    """
    if count <= 0:
        raise ValueError("count must be positive")
    rng = random.Random(seed)
    real_texts = preloaded_texts if preloaded_texts is not None else (
        load_real_text_dataset(text_dataset_dir) if text_dataset_dir else None
    )
    reqs: list[cc.CompositeRequest] = []
    vision_source = "none"

    if sub_id == "ad_1_short_cmd":
        for i in range(count):
            road = AD_CITIES_AND_ROADS[(seed + i * 5) % len(AD_CITIES_AND_ROADS)]
            wx = AD_WEATHER_LIGHTING[(seed + i * 7) % len(AD_WEATHER_LIGHTING)]
            tool = AD_TOOL_SCHEMAS[(seed + i * 3) % len(AD_TOOL_SCHEMAS)]
            alt_tool = AD_TOOL_SCHEMAS[(seed + i * 3 + 5) % len(AD_TOOL_SCHEMAS)]
            model_name = _VEHICLE_MODELS[(seed + i) % len(_VEHICLE_MODELS)]
            speaker = _PASSENGER_SPEAKERS[(seed + i * 2) % len(_PASSENGER_SPEAKERS)]
            opening = _CMD_OPENINGS[(seed + i * 3) % len(_CMD_OPENINGS)]
            spd = 18 + ((seed + i * 19) % max(20, int(road["speed_limit"]) - 15))
            soc = 18 + ((seed + i * 11) % 78)
            salt = hashlib.sha256(f"{prefix_tag}:ad1:{seed}:{i}".encode()).hexdigest()[:10]
            default_q = (
                f"[{opening}#{salt}] 车型={model_name} | 声源={speaker} | 路段={road['city']}{road['road']}({road['scene']}) | "
                f"气象={wx['desc']} | 实时车速={spd}km/h 电量={soc}%。\n"
                f"可用工具Schema：{_format_tool_schema_subset([tool, alt_tool])}\n"
                f"请解析用户意图并输出符合 Schema 的 JSON 车控调用（优先评估 {tool['name']}：{tool['desc']}）及一句简短语音确认。"
            )
            prompt = _pick_real_text_or_fallback(
                real_texts, i, default_q
            ) if not real_texts else f"[{opening}#{salt}] 路段={road['city']}{road['road']} | {real_texts[i % len(real_texts)]}\n工具：{_format_tool_schema_subset([tool])}"
            reqs.append(cc.CompositeRequest(
                req_id=i, slice_id=sub_id, prompt=prompt, max_tokens=128,
                shared_prefix_key=f"{prefix_tag}:ad1:unique:{i}:{salt}",
                has_vision_frame=False, vision_frame_idx=i,
            ))

    elif sub_id == "ad_2_long_gen":
        for i in range(count):
            road = AD_CITIES_AND_ROADS[(seed + i * 7 + 3) % len(AD_CITIES_AND_ROADS)]
            wx = AD_WEATHER_LIGHTING[(seed + i * 5 + 2) % len(AD_WEATHER_LIGHTING)]
            dtc = AD_TROUBLESHOOTING_CASES[(seed + i * 3 + 1) % len(AD_TROUBLESHOOTING_CASES)]
            sec = AD_MANUAL_AND_LAW_SECTIONS[(seed + i * 5) % len(AD_MANUAL_AND_LAW_SECTIONS)]
            goal = _LONG_GEN_GOALS[(seed + i) % len(_LONG_GEN_GOALS)]
            salt = hashlib.sha256(f"{prefix_tag}:ad2:{seed}:{i}".encode()).hexdigest()[:10]
            prompt = (
                f"[长篇播报#{salt}-{road['city']}] 车辆正行驶在{road['city']}{road['road']}（{road['scene']}，限速 {road['speed_limit']}km/h），"
                f"当前外部环境为「{wx['desc']}」（能见度约 {wx['vis_m']} 米）。\n"
                f"车端自检捕获告警 {dtc['id']}（{dtc['subsys']}）：{dtc['symptom']}。\n"
                f"参考手册条款《{sec['title']}》：{sec['body']}\n{goal}"
            )
            if real_texts:
                prompt = f"[长篇播报#{salt}-{road['city']}] {real_texts[i % len(real_texts)]}\n结合工况（{wx['desc']}，{dtc['id']}）：{goal}"
            reqs.append(cc.CompositeRequest(
                req_id=i, slice_id=sub_id, prompt=prompt, max_tokens=512,
                shared_prefix_key=f"{prefix_tag}:ad2:unique:{i}:{salt}",
                has_vision_frame=False, vision_frame_idx=i,
            ))

    elif sub_id == "ad_3_vision_cockpit":
        if preloaded_vision is not None:
            vision_source, bundles = preloaded_vision
        else:
            vision_source, bundles = resolve_ad6_vision_source(
                vision_dataset_dir=vision_dataset_dir,
                allow_synthetic_vision=allow_synthetic_vision,
                num_cams=vision_cams,
                max_bundles=max(256, count),
            )
        vw, vh = parse_resolution(vision_res)
        for i in range(count):
            road = AD_CITIES_AND_ROADS[(seed + i * 3 + 1) % len(AD_CITIES_AND_ROADS)]
            wx = AD_WEATHER_LIGHTING[(seed + i * 7 + 4) % len(AD_WEATHER_LIGHTING)]
            vq = _VISION_QUESTIONS[(seed + i) % len(_VISION_QUESTIONS)]
            tool = AD_TOOL_SCHEMAS[(seed + i * 5) % len(AD_TOOL_SCHEMAS)]
            salt = hashlib.sha256(f"{prefix_tag}:ad3:{seed}:{i}".encode()).hexdigest()[:10]
            if vision_source == VISION_SOURCE_SYNTHETIC_UT:
                bundle = make_synthetic_vision_bundle(
                    req_idx=i, num_cams=vision_cams, width=vw, height=vh, salt=f"{prefix_tag}:{seed}"
                )
            else:
                bundle = bundles[(seed + i) % len(bundles)]
            cam_list = ",".join(ref[0] for ref in bundle.frame_refs)
            q_text = real_texts[i % len(real_texts)] if real_texts else vq
            prompt = (
                f"[环视多摄#{salt}] 机位=[{cam_list}] | 数据源={vision_source} | "
                f"位置={road['city']}{road['road']}({road['scene']}) | 气象={wx['desc']}({wx['vis_m']}m) | "
                f"联动车控={tool['name']}。\n{q_text}"
            )
            reqs.append(cc.CompositeRequest(
                req_id=i, slice_id=sub_id, prompt=prompt, max_tokens=160,
                shared_prefix_key=f"{prefix_tag}:ad3:vision:{i}:{bundle.bundle_id}",
                has_vision_frame=True, vision_frame_idx=i,
                vision_image_uris=bundle.image_uris,
                vision_frame_refs=bundle.frame_refs,
            ))
    else:
        return _build_ad6_advanced_requests(
            sub_id, count, rng=rng, seed=seed, prefix_tag=prefix_tag,
            concurrency=concurrency, shuffle_seed=shuffle_seed, real_texts=real_texts,
        ), "none"

    shuf_rng = random.Random(seed if shuffle_seed is None else shuffle_seed)
    shuf_rng.shuffle(reqs)
    return reqs, vision_source


def _build_ad6_advanced_requests(
    sub_id: str,
    count: int,
    *,
    rng: random.Random,
    seed: int,
    prefix_tag: str,
    concurrency: int,
    shuffle_seed: int | None,
    real_texts: list[str] | None,
) -> list[cc.CompositeRequest]:
    reqs: list[cc.CompositeRequest] = []
    if sub_id == "ad_4_longctx_hol":
        # 25% long requests split evenly between:
        #   - cold_long_upload (unique 16K-24K logs, 0% APC reuse -> true HOL pressure)
        #   - hot_manual_rag (shared manual header at byte 0 + dynamic retrieval tail)
        # 75% short interactive car-control commands (~512 tok, TTFT <= 800ms)
        shared_manual = _build_diverse_long_automotive_doc(
            rng, target_tokens=16384, doc_tag=f"{prefix_tag}-AD4-SHARED-MANUAL", seed_offset=seed
        )
        for i in range(count):
            road = AD_CITIES_AND_ROADS[(seed + i * 5) % len(AD_CITIES_AND_ROADS)]
            wx = AD_WEATHER_LIGHTING[(seed + i * 3) % len(AD_WEATHER_LIGHTING)]
            dtc = AD_TROUBLESHOOTING_CASES[(seed + i * 7) % len(AD_TROUBLESHOOTING_CASES)]
            tool = AD_TOOL_SCHEMAS[(seed + i * 3) % len(AD_TOOL_SCHEMAS)]
            salt = hashlib.sha256(f"{prefix_tag}:ad4:{seed}:{i}".encode()).hexdigest()[:10]
            if i % 4 == 0:
                is_cold = ((i // 4) % 2 == 0)
                q = real_texts[i % len(real_texts)] if real_texts else (
                    f"基于上方完整整车手册与 CAN/NOA 行车日志，复盘 {road['city']}{road['road']} 的 "
                    f"{dtc['id']}（{dtc['subsys']}）处置策略，列出 3 条关键安全动作。"
                )
                if is_cold:
                    cold_doc = _build_diverse_long_automotive_doc(
                        rng,
                        target_tokens=rng.randint(16384, 24576),
                        doc_tag=f"{prefix_tag}-AD4-COLD-{i}-{salt}",
                        seed_offset=seed + i * 53,
                    )
                    prompt = f"{cold_doc}\n[冷长文复盘任务#{salt}] {q}"
                    key = f"{prefix_tag}:ad4_cold:{i}:{salt}"
                    tier = "cold_long_upload"
                else:
                    # Keep shared manual header strictly at byte 0; dynamic query/salt stays at tail.
                    prompt = f"{shared_manual}\n[手册检索追问#{salt}] {q}"
                    key = f"{prefix_tag}:ad4_hot_rag"
                    tier = "hot_manual_rag"
                reqs.append(cc.CompositeRequest(
                    req_id=i, slice_id=sub_id, prompt=prompt, max_tokens=192,
                    shared_prefix_key=key,
                    ttft_sla_ms_override=3000.0, tpot_sla_ms_override=50.0,
                    request_tier=tier,
                ))
            else:
                short_q = real_texts[i % len(real_texts)] if real_texts else (
                    f"请结合车速与「{wx['desc']}」路况立即输出 {tool['name']} 的标准 JSON 参数与语音反馈。"
                )
                prompt = (
                    f"可用工具={_format_tool_schema_subset([tool])}\n"
                    f"路段={road['city']}{road['road']} | [短流车控#{salt}] {short_q}"
                )
                reqs.append(cc.CompositeRequest(
                    req_id=i, slice_id=sub_id, prompt=prompt, max_tokens=128,
                    shared_prefix_key=f"{prefix_tag}:ad4_short:{i}:{salt}",
                    ttft_sla_ms_override=800.0, tpot_sla_ms_override=50.0,
                    request_tier="short_cmd",
                ))
        shuf_rng = random.Random(seed if shuffle_seed is None else shuffle_seed)
        shuf_rng.shuffle(reqs)
        return reqs

    if sub_id == "ad_5_fleet_hotspot":
        num_tenants = len(AD_FLEET_TENANTS)
        tenant_prefixes = [
            _build_fleet_tenant_shared_prefix(
                rng,
                tenant_idx=t,
                target_tokens=rng.randint(7168, 10240),
                prefix_tag=prefix_tag,
            )
            for t in range(num_tenants)
        ]
        for i in range(count):
            rank = cc._zipf_rank(rng, num_tenants, alpha=1.30)
            tenant = AD_FLEET_TENANTS[rank]
            tool = AD_TOOL_SCHEMAS[(seed + i * 5) % len(AD_TOOL_SCHEMAS)]
            road = AD_CITIES_AND_ROADS[(seed + i * 3 + rank) % len(AD_CITIES_AND_ROADS)]
            salt = hashlib.sha256(f"{prefix_tag}:ad5:{seed}:{i}".encode()).hexdigest()[:10]
            q = real_texts[i % len(real_texts)] if real_texts else (
                f"针对 {tenant['org']}（{road['city']}{road['road']}）突发预警「{tenant['alert']}」，"
                f"调用 {tool['name']} 并输出 2 句车端安全调度播报。"
            )
            prompt = f"{tenant_prefixes[rank]}\n[车队请求#{salt}-T{rank:02d}] {q}"
            reqs.append(cc.CompositeRequest(
                req_id=i, slice_id=sub_id, prompt=prompt, max_tokens=128,
                shared_prefix_key=f"{prefix_tag}:ad5:tenant:{rank:02d}",
            ))
        shuf_rng = random.Random(seed if shuffle_seed is None else shuffle_seed)
        shuf_rng.shuffle(reqs)
        return reqs

    if sub_id == "ad_6_tidal_elastic":
        # Strict black-box 3-phase tidal switching (never shuffled):
        # Phase 1: Morning/Evening Peak Prefill (12K-16K cold fleet/manual context, 48-tok short alert)
        # Phase 2: Nighttime Long-Gen (256-512 short prompt, 512-tok detailed trip review/diagnostic)
        # Phase 3: Return to Peak Prefill (12K-16K cold context, 48-tok short alert)
        # Ensure >= 2 waves/phase on formal multi-wave runs while preserving small-count UTs.
        min_phase_waves = int(concurrency) * 2 if count >= int(concurrency) * 6 else int(concurrency)
        phase_len = max(1, (count + 2) // 3, min_phase_waves)
        total_tidal = phase_len * 3
        p1_end = phase_len
        p2_end = phase_len * 2
        for i in range(total_tidal):
            road = AD_CITIES_AND_ROADS[(seed + i * 5) % len(AD_CITIES_AND_ROADS)]
            wx = AD_WEATHER_LIGHTING[(seed + i * 7) % len(AD_WEATHER_LIGHTING)]
            dtc = AD_TROUBLESHOOTING_CASES[(seed + i * 3) % len(AD_TROUBLESHOOTING_CASES)]
            salt = hashlib.sha256(f"{prefix_tag}:ad6:{seed}:{i}".encode()).hexdigest()[:10]
            if i < p1_end or i >= p2_end:
                in_len = rng.randint(12288, 16384)
                doc = _build_diverse_long_automotive_doc(
                    rng, target_tokens=in_len, doc_tag=f"{prefix_tag}-TIDAL-P-{i}-{salt}", seed_offset=seed + i * 19
                )
                prompt = (
                    f"{doc}\n[高峰长预填#{salt}] 汇总 {road['city']}{road['road']} 在「{wx['desc']}」下 "
                    f"{dtc['id']} 风险并用两句话给出接管结论。"
                )
                reqs.append(cc.CompositeRequest(
                    req_id=i, slice_id=sub_id, prompt=prompt, max_tokens=48,
                    shared_prefix_key=f"{prefix_tag}:ad6_tidal_p:{i}:{salt}",
                    request_tier="peak_prefill",
                ))
            else:
                prompt = (
                    f"[夜间长复盘#{salt}] 车型={_VEHICLE_MODELS[i % len(_VEHICLE_MODELS)]} | "
                    f"路段={road['city']}{road['road']} | 气象={wx['desc']} | 告警={dtc['id']}({dtc['symptom']})。\n"
                    f"请生成详尽的夜间行车复盘报告：涵盖感知边界分析、三电热管理评估、次日维保检查项与安全驾驶建议。"
                )
                reqs.append(cc.CompositeRequest(
                    req_id=i, slice_id=sub_id, prompt=prompt, max_tokens=512,
                    shared_prefix_key=f"{prefix_tag}:ad6_tidal_d:{i}:{salt}",
                    request_tier="night_long_gen",
                ))
        return reqs

    raise ValueError(f"Unknown AD-6 sub_id: {sub_id!r}")


def audit_corpus_diversity(
    requests: list[cc.CompositeRequest],
    *,
    prefix_window: int = 160,
    cold_cache_expected: bool | None = None,
) -> dict[str, Any]:
    """Quantify prompt diversity, anti-monotony health, and vision frame uniqueness."""
    n = len(requests)
    if n == 0:
        return {
            "total_requests": 0,
            "unique_prefix_ratio": 0.0,
            "unique_prompt_ratio": 0.0,
            "unique_suffix_ratio": 0.0,
            "vocab_size": 0,
            "topic_coverage_count": 0,
            "mechanical_repeat_rate": 0.0,
            "vision_frame_count": 0,
            "vision_unique_hash_ratio": 1.0,
            "passed": False,
            "issues": ["empty request list"],
        }

    prefixes = {r.prompt[:prefix_window] for r in requests}
    suffixes = {r.prompt[-prefix_window:] for r in requests}
    full_hashes = {hashlib.sha256(r.prompt.encode("utf-8")).hexdigest() for r in requests}

    vocab: set[str] = set()
    cities_seen: set[str] = set()
    weathers_seen: set[str] = set()
    tools_seen: set[str] = set()
    city_names = tuple({c["city"] for c in AD_CITIES_AND_ROADS})
    wx_codes = tuple(w["desc"][:4] for w in AD_WEATHER_LIGHTING)
    tool_names = tuple(t["name"] for t in AD_TOOL_SCHEMAS)

    mech_dup_prompts = 0
    for r in requests:
        toks = re.findall(r"[\u4e00-\u9fff]{2,4}|[A-Za-z_][A-Za-z0-9_-]{2,}", r.prompt[:8000])
        vocab.update(toks)
        for c in city_names:
            if c in r.prompt:
                cities_seen.add(c)
        for w in wx_codes:
            if w in r.prompt:
                weathers_seen.add(w)
        for t in tool_names:
            if t in r.prompt:
                tools_seen.add(t)
        # Mechanical filler detector: check if identical long lines repeat consecutively
        lines = [ln.strip() for ln in r.prompt.splitlines() if len(ln.strip()) >= 24]
        if len(lines) >= 6:
            unique_lines = len(set(lines))
            if unique_lines / len(lines) < 0.70:
                mech_dup_prompts += 1

    vision_hashes: list[str] = []
    for r in requests:
        if r.vision_frame_refs:
            vision_hashes.extend(ref[2] for ref in r.vision_frame_refs)
        elif r.vision_image_uris:
            vision_hashes.extend(hashlib.sha256(u.encode("utf-8")).hexdigest() for u in r.vision_image_uris)
    v_cnt = len(vision_hashes)
    v_uniq_ratio = round(len(set(vision_hashes)) / v_cnt, 4) if v_cnt > 0 else 1.0

    uniq_pref_ratio = round(len(prefixes) / n, 4)
    uniq_prompt_ratio = round(len(full_hashes) / n, 4)
    uniq_suf_ratio = round(len(suffixes) / n, 4)
    mech_rate = round(mech_dup_prompts / n, 4)
    topic_count = len(cities_seen) + len(weathers_seen) + len(tools_seen)

    issues: list[str] = []
    if uniq_prompt_ratio < 0.95:
        issues.append(f"unique_prompt_ratio={uniq_prompt_ratio} < 0.95")
    if cold_cache_expected is True and uniq_pref_ratio < 0.95:
        issues.append(f"cold-cache subset unique_prefix_ratio={uniq_pref_ratio} < 0.95")
    if mech_rate > 0.05:
        issues.append(f"mechanical_repeat_rate={mech_rate} > 0.05")
    if v_cnt > 0 and v_uniq_ratio < 0.50:
        issues.append(f"vision_unique_hash_ratio={v_uniq_ratio} < 0.50")

    return {
        "total_requests": n,
        "unique_prefix_ratio": uniq_pref_ratio,
        "unique_prompt_ratio": uniq_prompt_ratio,
        "unique_suffix_ratio": uniq_suf_ratio,
        "vocab_size": len(vocab),
        "cities_covered": len(cities_seen),
        "weather_covered": len(weathers_seen),
        "tools_covered": len(tools_seen),
        "topic_coverage_count": topic_count,
        "mechanical_repeat_rate": mech_rate,
        "vision_frame_count": v_cnt,
        "vision_unique_hash_ratio": v_uniq_ratio,
        "passed": len(issues) == 0,
        "issues": issues,
    }


def summarize_vision_provenance(
    requests: list[cc.CompositeRequest],
    vision_data_source: str,
) -> dict[str, Any]:
    """Summarize relative paths, byte entropy, and SHA-256 provenance for vision requests."""
    all_refs = [ref for r in requests for ref in r.vision_frame_refs]
    if not all_refs:
        return {
            "vision_data_source": vision_data_source,
            "vision_requests": sum(1 for r in requests if r.has_vision_frame),
            "total_frames": 0,
            "unique_sha256_count": 0,
            "unique_sha256_ratio": 0.0,
            "avg_image_bytes": 0,
            "sample_frames": [],
        }
    shas = [ref[2] for ref in all_refs]
    sizes = [int(ref[3]) for ref in all_refs]
    cams = sorted({ref[0] for ref in all_refs})
    return {
        "vision_data_source": vision_data_source,
        "vision_requests": sum(1 for r in requests if r.has_vision_frame),
        "cameras": cams,
        "cams_per_request": max((len(r.vision_frame_refs) for r in requests if r.vision_frame_refs), default=0),
        "total_frames": len(all_refs),
        "unique_sha256_count": len(set(shas)),
        "unique_sha256_ratio": round(len(set(shas)) / len(all_refs), 4),
        "avg_image_bytes": round(sum(sizes) / len(sizes), 1),
        "min_image_bytes": min(sizes),
        "max_image_bytes": max(sizes),
        "sample_frames": [
            {"cam_id": ref[0], "rel_path": ref[1], "sha256": ref[2][:16], "bytes": int(ref[3])}
            for ref in all_refs[:8]
        ],
    }


def _sha256_file(path: Path) -> tuple[str, int]:
    h = hashlib.sha256()
    total = 0
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
            total += len(chunk)
    return h.hexdigest(), total


def _is_safe_tar_member(member_name: str) -> bool:
    norm = member_name.lstrip("./")
    if not norm or norm.startswith("/") or ".." in Path(norm).parts:
        return False
    return True


def _should_extract_nuscenes_member(member_name: str, cam_names: tuple[str, ...], cameras_only: bool) -> bool:
    norm = member_name.lstrip("./")
    if not _is_safe_tar_member(norm):
        return False
    if not cameras_only:
        return True
    parts = Path(norm).parts
    if len(parts) >= 2 and parts[0] == "samples" and parts[1] in cam_names:
        return True
    if len(parts) >= 2 and parts[0].startswith("v1.0") and norm.endswith(".json"):
        return True
    return False


def prepare_nuscenes_dataset(
    *,
    out_dir: str | Path,
    raw_tgz: str | Path | None = None,
    cameras_only: bool = True,
    num_cams: int = 4,
    max_bundles: int = 512,
) -> dict[str, Any]:
    """Verify/extract official nuScenes v1.0-mini tarball and write `ad6_vision_manifest.json`.

    With `cameras_only=True` (default), extracts ONLY `samples/CAM_{FRONT,FRONT_LEFT,
    FRONT_RIGHT,BACK}` (or 6 cams if `num_cams > 4`) and `v1.0-mini/*.json`, skipping
    ~3.5 GB of LiDAR sweeps so disk usage stays ~300 MB.
    """
    import tarfile

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    cams = max(1, int(num_cams))
    cam_names = NUSCENES_DEFAULT_CAMS[:cams] if cams <= 4 else NUSCENES_ALL_CAMS[:cams]

    raw_sha256 = ""
    raw_bytes = 0
    extracted_files = 0
    if raw_tgz is not None:
        tgz_path = Path(raw_tgz)
        if not tgz_path.is_file():
            raise FileNotFoundError(f"Raw nuScenes tarball not found: {raw_tgz}")
        raw_sha256, raw_bytes = _sha256_file(tgz_path)
        with tarfile.open(tgz_path, mode="r:*") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                if not _should_extract_nuscenes_member(member.name, cam_names, cameras_only):
                    continue
                rel = member.name.lstrip("./")
                dest = out_root / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                src_fh = tf.extractfile(member)
                if src_fh is not None:
                    dest.write_bytes(src_fh.read())
                    extracted_files += 1

    bundles = load_nuscenes_multicam_bundles(out_root, num_cams=cams, max_bundles=max_bundles)
    if not bundles:
        raise ValueError(
            f"No synchronized {cams}-camera nuScenes frames found under {out_root}. "
            f"Download official v1.0-mini.tgz ({NUSCENES_MINI_BYTES} bytes) from {NUSCENES_MINI_URL} "
            f"and pass `--raw-tgz <path>/v1.0-mini.tgz --out-dir <dir> --cameras-only`."
        )

    scene_descs: list[str] = []
    for scene_json in sorted(out_root.glob("v1.0*/scene.json")):
        try:
            raw_scenes = json.loads(scene_json.read_text(encoding="utf-8"))
            if isinstance(raw_scenes, list):
                scene_descs.extend(
                    str(s.get("description") or s.get("name") or "")
                    for s in raw_scenes
                    if isinstance(s, dict) and (s.get("description") or s.get("name"))
                )
        except Exception:
            pass

    all_refs = [ref for b in bundles for ref in b.frame_refs]
    shas = [ref[2] for ref in all_refs]
    sizes = [int(ref[3]) for ref in all_refs]
    manifest: dict[str, Any] = {
        "schema_version": "1.0.0",
        "dataset": "nuscenes_v1.0_mini",
        "vision_data_source": VISION_SOURCE_REAL_NUSCENES,
        "official_download_urls": [NUSCENES_MINI_URL, NUSCENES_MINI_MIRROR_URL],
        "official_tgz_expected_bytes": NUSCENES_MINI_BYTES,
        "raw_tgz_bytes": raw_bytes,
        "raw_tgz_sha256": raw_sha256,
        "matches_official_tgz_bytes": (raw_bytes == NUSCENES_MINI_BYTES) if raw_bytes > 0 else None,
        "cameras_only": bool(cameras_only),
        "extracted_files": extracted_files,
        "cameras": list(cam_names),
        "bundle_count": len(bundles),
        "frame_count": len(all_refs),
        "unique_sha256_count": len(set(shas)),
        "unique_sha256_ratio": round(len(set(shas)) / max(len(all_refs), 1), 4),
        "avg_image_bytes": round(sum(sizes) / max(len(sizes), 1), 1),
        "scene_descriptions": scene_descs,
        "bundles": [
            {
                "bundle_id": b.bundle_id,
                "scene_hint": scene_descs[idx % len(scene_descs)] if scene_descs else b.scene_hint,
                "frames": [
                    {"cam_id": ref[0], "rel_path": ref[1], "sha256": ref[2], "bytes": int(ref[3])}
                    for ref in b.frame_refs
                ],
            }
            for idx, b in enumerate(bundles)
        ],
    }
    manifest_path = out_root / "ad6_vision_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {
        "ok": True,
        "manifest_path": str(manifest_path),
        "vision_data_source": VISION_SOURCE_REAL_NUSCENES,
        "raw_tgz_bytes": raw_bytes,
        "raw_tgz_sha256": raw_sha256,
        "matches_official_tgz_bytes": manifest["matches_official_tgz_bytes"],
        "extracted_files": extracted_files,
        "bundle_count": manifest["bundle_count"],
        "frame_count": manifest["frame_count"],
        "unique_sha256_ratio": manifest["unique_sha256_ratio"],
        "avg_image_bytes": manifest["avg_image_bytes"],
        "scene_count": len(scene_descs),
    }


def _main_impl(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="AD-6 Automotive Corpus & Real Multi-Camera Vision Dataset Tool")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_panda = sub.add_parser(
        "prepare-pandaset",
        help="Extract CC-BY-4.0 PandaSet multi-camera subset via HTTP Range (skips 44GB LiDAR, ~220MB)",
    )
    p_panda.add_argument("--url", default="", help="Optional PandaSet ZIP URL override (default HuggingFace CC-BY-4.0 mirror)")
    p_panda.add_argument("--local-zip", default="", help="Optional local pandaset.zip path (offline / test mode)")
    p_panda.add_argument("--out-dir", required=True, help="Output dataset directory")
    p_panda.add_argument("--cams", type=int, default=4, help="Number of synchronized cameras (default 4, max 6)")
    p_panda.add_argument("--max-bundles", type=int, default=240, help="Target synchronized multi-cam bundles (default 240 ~= 220MB)")
    p_panda.add_argument("--workers", type=int, default=8, help="Concurrent HTTP Range fetch workers (default 8)")

    p_prep = sub.add_parser("prepare-nuscenes", help="Verify/extract nuScenes v1.0-mini & build ad6_vision_manifest.json")
    p_prep.add_argument("--raw-tgz", default="", help="Path to downloaded official v1.0-mini.tgz")
    p_prep.add_argument("--out-dir", required=True, help="Output dataset directory")
    p_prep.add_argument("--cameras-only", action="store_true", help="Extract only 4/6 camera JPEGs + v1.0-mini/*.json (~300MB)")
    p_prep.add_argument("--cams", type=int, default=4, help="Number of synchronized cameras (default 4)")
    p_prep.add_argument("--max-bundles", type=int, default=512)

    p_insp = sub.add_parser("inspect-vision", help="Inspect a real multi-camera dataset directory or JSONL manifest")
    p_insp.add_argument("--vision-dataset-dir", required=True)
    p_insp.add_argument("--cams", type=int, default=4)

    p_aud = sub.add_parser("audit-corpus", help="Audit AD-6 prompt diversity for a subset")
    p_aud.add_argument("--subset", default="ad_1_short_cmd")
    p_aud.add_argument("--count", type=int, default=48)
    p_aud.add_argument("--seed", type=int, default=20261230)
    p_aud.add_argument("--vision-dataset-dir", default="")
    p_aud.add_argument("--allow-synthetic-vision", action="store_true")
    p_aud.add_argument("--vision-res", default="1280x720")
    p_aud.add_argument("--cams", type=int, default=4)

    args = ap.parse_args(argv)
    if args.cmd == "prepare-pandaset":
        from infer_rsi.bench.pandaset_loader import PANDASET_HF_ZIP_URL, prepare_pandaset_dataset
        rep = prepare_pandaset_dataset(
            out_dir=args.out_dir,
            zip_url=args.url or PANDASET_HF_ZIP_URL,
            local_zip=args.local_zip or None,
            num_cams=args.cams,
            max_bundles=args.max_bundles,
            workers=args.workers,
        )
        print(json.dumps(rep, ensure_ascii=False, indent=2))
        return 0
    if args.cmd == "prepare-nuscenes":
        rep = prepare_nuscenes_dataset(
            out_dir=args.out_dir,
            raw_tgz=args.raw_tgz or None,
            cameras_only=bool(args.cameras_only),
            num_cams=args.cams,
            max_bundles=args.max_bundles,
        )
        print(json.dumps(rep, ensure_ascii=False, indent=2))
        return 0
    if args.cmd == "inspect-vision":
        src, bundles = load_real_vision_dataset(args.vision_dataset_dir, num_cams=args.cams)
        all_refs = [ref for b in bundles for ref in b.frame_refs]
        shas = [ref[2] for ref in all_refs]
        rep = {
            "vision_data_source": src,
            "bundle_count": len(bundles),
            "frame_count": len(all_refs),
            "unique_sha256_ratio": round(len(set(shas)) / max(len(all_refs), 1), 4),
            "avg_image_bytes": round(sum(r[3] for r in all_refs) / max(len(all_refs), 1), 1),
        }
        print(json.dumps(rep, ensure_ascii=False, indent=2))
        return 0
    reqs, vsrc = build_ad6_subdataset_requests(
        args.subset, args.count, seed=args.seed,
        vision_dataset_dir=args.vision_dataset_dir or None,
        allow_synthetic_vision=bool(args.allow_synthetic_vision),
        vision_res=args.vision_res, vision_cams=args.cams,
    )
    cold = args.subset in ("ad_1_short_cmd", "ad_2_long_gen", "ad_3_vision_cockpit", "ad_6_tidal_elastic")
    rep = {
        "subset": args.subset,
        "vision_data_source": vsrc,
        "diversity": audit_corpus_diversity(reqs, cold_cache_expected=cold),
    }
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    if os.environ.get("INFER_RSI_PROFILE_LOG", "").strip().lower() not in {"0", "off", "false", "none"}:
        try:
            from infer_rsi.ops.tool_kb_profiler import profile_cli_main
            return profile_cli_main("ad6_corpus", _main_impl, argv)
        except ImportError:
            pass
    return _main_impl(argv)


if __name__ == "__main__":
    raise SystemExit(main())
