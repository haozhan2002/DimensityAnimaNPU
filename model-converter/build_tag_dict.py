#!/usr/bin/env python3
"""
Build the offline bilingual Danbooru + Anima tag dictionary for Dimensity Anima NPU.

Sources (all GPL-3.0 / MIT compatible):
  - xhoxye/BooruTagCart danbooru.csv (GPL-3.0): ~150k Danbooru tags with category,
    post_count, English aliases, and human-curated Simplified Chinese translations.
  - Built-in Anima-Turbo official quality / score / temporal / safety tags.

Outputs:
  - android-app/app/src/main/assets/tags/anima_danbooru_zh.tsv.gz
      TAB-separated: tag\tcat\tcount\tzh\taliases
      (Sorted by popularity descending; underscores normalized to Anima space style
       except score_N and kaomoji/emoticons.)
  - android-app/app/src/main/assets/tags/anima_tag_categories.json
      Curated bilingual quick-pick catalog for the in-app Tag Browser dialog.
"""

import argparse
import csv
import gzip
import io
import json
import os
import re
import urllib.request
from pathlib import Path

BOORU_TAG_CART_URL = "https://raw.githubusercontent.com/xhoxye/BooruTagCart/main/danbooru.csv"

# Category codes matching Danbooru:
#   0 = General (通用)
#   1 = Artist (画师 -> auto-prefix '@' for Anima)
#   3 = Copyright / Series (作品)
#   4 = Character (角色)
#   5 = Meta / Quality / Year / Rating (画质/元标签)

ANIMA_EXTRA_TAGS = [
    # (tag, cat, count, zh, aliases)
    ("masterpiece", 5, 9_500_000, "杰作|最高画质", "best_art,hq"),
    ("best quality", 5, 9_400_000, "最佳画质|高质量", "best_quality"),
    ("good quality", 5, 4_500_000, "良好画质", "good_quality"),
    ("normal quality", 5, 3_500_000, "普通画质", "normal_quality"),
    ("low quality", 5, 6_000_000, "低画质|常用负向词", "low_quality"),
    ("worst quality", 5, 7_000_000, "最差画质|常用负向词", "worst_quality"),
    ("score_9", 5, 8_800_000, "Anima 最高审美评分(9分)", "score9"),
    ("score_8", 5, 8_700_000, "Anima 极高审美评分(8分)", "score8"),
    ("score_7", 5, 8_600_000, "Anima 推荐审美评分(7分)", "score7"),
    ("score_6", 5, 5_000_000, "Anima 中高审美评分(6分)", "score6"),
    ("score_5", 5, 3_000_000, "Anima 中等审美评分(5分)", "score5"),
    ("score_4", 5, 2_000_000, "Anima 较低审美评分(4分)", "score4"),
    ("score_3", 5, 1_500_000, "Anima 低审美评分(3分)", "score3"),
    ("score_2", 5, 1_200_000, "Anima 极低审美评分(2分)", "score2"),
    ("score_1", 5, 1_000_000, "Anima 最低审美评分(1分)", "score1"),
    ("newest", 5, 8_200_000, "最新现代二次元画风(Anima年代词)", "modern"),
    ("recent", 5, 6_200_000, "近期画风(Anima年代词)", ""),
    ("mid", 5, 4_200_000, "中期画风(Anima年代词)", ""),
    ("early", 5, 3_200_000, "早期画风(Anima年代词)", ""),
    ("old", 5, 3_100_000, "复古画风(Anima年代词)", ""),
    ("year 2025", 5, 7_500_000, "2025年画风", "2025"),
    ("year 2024", 5, 7_400_000, "2024年画风", "2024"),
    ("year 2023", 5, 6_500_000, "2023年画风", "2023"),
    ("year 2022", 5, 5_500_000, "2022年画风", "2022"),
    ("year 2020", 5, 4_500_000, "2020年画风", "2020"),
    ("year 2015", 5, 3_500_000, "2015年画风", "2015"),
    ("year 2010", 5, 3_000_000, "2010年画风", "2010"),
    ("year 2000", 5, 2_500_000, "2000年代复古画风", "2000"),
    ("safe", 5, 8_500_000, "全年龄安全分级(SFW)", "sfw,general"),
    ("sensitive", 5, 7_800_000, "轻度性感分级(微擦边)", "questionable"),
    ("nsfw", 5, 7_000_000, "成人向分级(NSFW)", "r18"),
    ("explicit", 5, 6_500_000, "露骨分级(R18)", "r18"),
    ("bad anatomy", 5, 5_200_000, "解剖结构崩坏|负向词", "bad_anatomy"),
    ("bad hands", 5, 5_100_000, "手部崩坏|负向词", "bad_hands"),
    ("missing fingers", 5, 4_200_000, "缺少手指|负向词", "missing_fingers"),
    ("extra digits", 5, 4_100_000, "多余手指|负向词", "extra_digits,extra_fingers"),
    ("fewer digits", 5, 3_800_000, "手指过少|负向词", "fewer_digits"),
    ("mutated hands", 5, 3_600_000, "手部畸形|负向词", "mutated_hands"),
    ("cropped", 5, 3_500_000, "画面裁切|负向词", ""),
    ("jpeg artifacts", 5, 3_400_000, "JPEG压缩伪影|负向词", "jpeg_artifacts"),
    ("cinematic lighting", 0, 2_800_000, "电影级光影", "cinematic_lighting"),
    ("volumetric lighting", 0, 2_400_000, "体积光|丁达尔效应", "volumetric_lighting"),
    ("rim light", 0, 2_200_000, "轮廓光|边缘光", "rim_light,rim_lighting"),
    ("anime illustration", 5, 3_000_000, "二次元插画风格", "anime_illustration"),
    ("detailed background", 0, 2_600_000, "精细背景", "detailed_background"),
    ("glowing cyan eyes", 0, 1_500_000, "发光青色眼眸", "glowing_cyan_eyes"),
    ("floating petals", 0, 1_400_000, "飘落花瓣", "floating_petals"),
]

# Curated quick-browse categories (inspired by tag-select.nai4.top + Anima official conventions)
CURATED_CATEGORIES = [
    {
        "name": "Anima 画质·年代·分级",
        "icon": "★",
        "tags": [
            ["masterpiece", "杰作", 5],
            ["best quality", "最佳画质", 5],
            ["score_9", "审美9分", 5],
            ["score_8", "审美8分", 5],
            ["score_7", "审美7分(推荐)", 5],
            ["newest", "最新画风", 5],
            ["recent", "近期画风", 5],
            ["year 2025", "2025画风", 5],
            ["year 2024", "2024画风", 5],
            ["absurdres", "超高分辨率", 5],
            ["highres", "高分辨率", 5],
            ["safe", "全年龄(SFW)", 5],
            ["sensitive", "轻度性感", 5],
            ["official art", "官方立绘风", 5],
            ["anime illustration", "二次元插画", 5],
            ["game cg", "游戏CG质感", 5],
        ],
    },
    {
        "name": "负向避坑常用",
        "icon": "✕",
        "tags": [
            ["lowres", "低分辨率", 5],
            ["worst quality", "最差画质", 5],
            ["low quality", "低画质", 5],
            ["bad anatomy", "人体结构崩坏", 5],
            ["bad hands", "手部崩坏", 5],
            ["missing fingers", "缺少手指", 5],
            ["extra digits", "多余手指", 5],
            ["blurry", "画面模糊", 0],
            ["watermark", "水印", 5],
            ["signature", "签名", 5],
            ["text", "多余文字", 0],
            ["jpeg artifacts", "压缩噪点", 5],
            ["cropped", "构图裁切", 5],
            ["monochrome", "单色/黑白", 0],
            ["3d", "3D渲染感", 0],
        ],
    },
    {
        "name": "人数·视角·构图",
        "icon": "◎",
        "tags": [
            ["1girl", "1个女孩", 0],
            ["2girls", "2个女孩", 0],
            ["1boy", "1个男孩", 0],
            ["solo", "单人", 0],
            ["portrait", "肖像特写", 0],
            ["upper body", "上半身", 0],
            ["cowboy shot", "七分身/牛仔镜头", 0],
            ["full body", "全身", 0],
            ["close-up", "特写镜头", 0],
            ["looking at viewer", "直视镜头", 0],
            ["looking away", "看向别处", 0],
            ["looking back", "回眸", 0],
            ["from above", "俯视视角", 0],
            ["from below", "仰视视角", 0],
            ["from behind", "背影视角", 0],
            ["from side", "侧面视角", 0],
            ["dutch angle", "倾斜构图", 0],
            ["dynamic angle", "动感视角", 0],
            ["wide shot", "广角远景", 0],
            ["pov", "第一人称视角", 0],
        ],
    },
    {
        "name": "发色与发型",
        "icon": "❀",
        "tags": [
            ["silver hair", "银发", 0],
            ["white hair", "白发", 0],
            ["black hair", "黑发", 0],
            ["blonde hair", "金发", 0],
            ["pink hair", "粉发", 0],
            ["blue hair", "蓝发", 0],
            ["red hair", "红发", 0],
            ["purple hair", "紫发", 0],
            ["brown hair", "棕发", 0],
            ["green hair", "绿发", 0],
            ["multicolored hair", "多色挑染", 0],
            ["gradient hair", "渐变发色", 0],
            ["long hair", "长发", 0],
            ["very long hair", "超长发", 0],
            ["short hair", "短发", 0],
            ["medium hair", "中长发", 0],
            ["twintails", "双马尾", 0],
            ["ponytail", "高马尾", 0],
            ["side ponytail", "侧马尾", 0],
            ["braid", "麻花辫", 0],
            ["bob cut", "波波头", 0],
            ["hime cut", "姬发式", 0],
            ["bangs", "刘海", 0],
            ["blunt bangs", "齐刘海", 0],
            ["ahoge", "呆毛", 0],
            ["floating hair", "飘逸长发", 0],
        ],
    },
    {
        "name": "瞳色与神态表情",
        "icon": "✦",
        "tags": [
            ["blue eyes", "蓝瞳", 0],
            ["red eyes", "红瞳", 0],
            ["aqua eyes", "水色/青瞳", 0],
            ["yellow eyes", "金瞳", 0],
            ["purple eyes", "紫瞳", 0],
            ["green eyes", "绿瞳", 0],
            ["pink eyes", "粉瞳", 0],
            ["heterochromia", "异色瞳", 0],
            ["glowing eyes", "发光眼眸", 0],
            ["sparkling eyes", "星光眼", 0],
            ["smile", "微笑", 0],
            ["light smile", "浅笑", 0],
            ["grin", "露齿笑", 0],
            ["blush", "脸红", 0],
            ["open mouth", "张嘴", 0],
            ["closed eyes", "闭眼", 0],
            ["one eye closed", "眨眼(Wink)", 0],
            ["expressionless", "无口/面无表情", 0],
            ["smug", "得意笑", 0],
            ["surprised", "惊讶", 0],
            ["tears", "含泪", 0],
            ["pout", "鼓嘴/嘟嘴", 0],
        ],
    },
    {
        "name": "服装与饰品",
        "icon": "❖",
        "tags": [
            ["school uniform", "校服", 0],
            ["serafuku", "水手服", 0],
            ["blazer", "西装校服外套", 0],
            ["dress", "连衣裙", 0],
            ["white dress", "白裙", 0],
            ["sundress", "夏日吊带裙", 0],
            ["gothic lolita", "哥特萝莉装", 0],
            ["maid", "女仆装", 0],
            ["kimono", "和服", 0],
            ["china dress", "旗袍", 0],
            ["hanfu", "汉服", 0],
            ["hoodie", "连帽卫衣", 0],
            ["jacket", "夹克外套", 0],
            ["sweater", "毛衣", 0],
            ["bodysuit", "紧身战斗服", 0],
            ["armor", "盔甲", 0],
            ["swimsuit", "泳装", 0],
            ["thighhighs", "过膝袜", 0],
            ["pantyhose", "连裤袜/丝袜", 0],
            ["choker", "颈环", 0],
            ["gloves", "手套", 0],
            ["glasses", "眼镜", 0],
            ["headphones", "耳机", 0],
            ["hair ribbon", "发带/蝴蝶结", 0],
            ["witch hat", "魔女帽", 0],
            ["beret", "贝雷帽", 0],
            ["cat ears", "猫耳", 0],
            ["fox ears", "狐耳", 0],
            ["angel wings", "天使翅膀", 0],
            ["halo", "光环", 0],
        ],
    },
    {
        "name": "动作与姿态",
        "icon": "➤",
        "tags": [
            ["standing", "站立", 0],
            ["sitting", "坐姿", 0],
            ["lying", "躺姿", 0],
            ["walking", "行走", 0],
            ["running", "奔跑", 0],
            ["jumping", "跳跃", 0],
            ["floating", "悬浮空中", 0],
            ["leaning forward", "身体前倾", 0],
            ["hand on hip", "单手叉腰", 0],
            ["arms up", "举起双手", 0],
            ["peace sign", "剪刀手", 0],
            ["holding sword", "手持长剑", 0],
            ["holding flower", "手持花朵", 0],
            ["holding umbrella", "打伞", 0],
            ["holding phone", "拿手机", 0],
            ["holding cup", "端杯子", 0],
            ["reading", "看书", 0],
            ["wind lift", "微风吹拂", 0],
        ],
    },
    {
        "name": "场景与背景",
        "icon": "⛰",
        "tags": [
            ["cyberpunk", "赛博朋克", 0],
            ["cityscape", "城市天际线", 0],
            ["night sky", "夜空", 0],
            ["starry sky", "繁星夜空", 0],
            ["rooftop", "天台", 0],
            ["cherry blossoms", "樱花树", 0],
            ["classroom", "教室", 0],
            ["beach", "海滩", 0],
            ["ocean", "大海", 0],
            ["forest", "森林", 0],
            ["flower field", "花海", 0],
            ["ruins", "废墟遗迹", 0],
            ["cafe", "咖啡馆", 0],
            ["library", "图书馆", 0],
            ["bedroom", "卧室", 0],
            ["shrine", "神社", 0],
            ["fantasy", "奇幻世界", 0],
            ["sunset", "日落黄昏", 0],
            ["rain", "雨景", 0],
            ["snowing", "下雪", 0],
            ["indoors", "室内", 0],
            ["outdoors", "室外", 0],
            ["simple background", "简洁背景", 0],
            ["white background", "纯白背景", 0],
        ],
    },
    {
        "name": "光影·氛围·画风",
        "icon": "☀",
        "tags": [
            ["cinematic lighting", "电影级光影", 0],
            ["rim light", "轮廓光", 0],
            ["backlighting", "逆光", 0],
            ["volumetric lighting", "体积光/丁达尔光", 0],
            ["neon lights", "霓虹灯光", 0],
            ["lens flare", "镜头光晕", 0],
            ["depth of field", "景深虚化", 0],
            ["bokeh", "散景光斑", 0],
            ["sunlight", "阳光", 0],
            ["moonlight", "月光", 0],
            ["dramatic shadow", "戏剧化阴影", 0],
            ["floating petals", "飘落花瓣", 0],
            ["sparkles", "星光粒子", 0],
            ["fireflies", "萤火虫", 0],
            ["cel shading", "赛璐璐平涂", 0],
            ["anime coloring", "日系动画上色", 0],
            ["watercolor (medium)", "水彩质感", 0],
            ["oil painting (medium)", "油画厚涂", 0],
            ["impasto", "厚涂笔触", 0],
            ["sketch", "手绘线稿感", 0],
            ["retro artstyle", "复古赛璐璐画风", 0],
        ],
    },
    {
        "name": "热门作品与角色",
        "icon": "♥",
        "tags": [
            ["hatsune miku", "初音未来", 4],
            ["frieren", "芙莉莲", 4],
            ["hakurei reimu", "博丽灵梦", 4],
            ["kirisame marisa", "雾雨魔理沙", 4],
            ["rem (re:zero)", "雷姆", 4],
            ["souryuu asuka langley", "明日香", 4],
            ["raiden shogun", "雷电将军", 4],
            ["furina (genshin impact)", "芙宁娜", 4],
            ["hu tao (genshin impact)", "胡桃", 4],
            ["firefly (honkai: star rail)", "流萤", 4],
            ["kafka (honkai: star rail)", "卡芙卡", 4],
            ["hoshino (blue archive)", "小鸟游星野", 4],
            ["shiroko (blue archive)", "砂狼白子", 4],
            ["amiya (arknights)", "阿米娅", 4],
            ["artoria pendragon (fate)", "阿尔托莉雅", 4],
            ["genshin impact", "原神", 3],
            ["honkai: star rail", "崩坏：星穹铁道", 3],
            ["blue archive", "蔚蓝档案", 3],
            ["arknights", "明日方舟", 3],
            ["touhou", "东方Project", 3],
            ["fate/grand order", "FGO", 3],
        ],
    },
    {
        "name": "热门画师 (@自动前缀)",
        "icon": "@",
        "tags": [
            ["wlop", "WLOP (厚涂华丽光影)", 1],
            ["ask (askzy)", "ASK (清冷精致厚涂)", 1],
            ["mika pikazo", "Mika Pikazo (高饱和撞色)", 1],
            ["loundraw", "loundraw (清透空气感)", 1],
            ["yoneyama mai", "米山舞 (强张力光影)", 1],
            ["kantoku", "监督 (通透日系美少女)", 1],
            ["rurudo", "rurudo (柔美精致细节)", 1],
            ["fuzichoco", "藤ちょこ (绚丽幻想色彩)", 1],
            ["anmi", "Anmi (轻盈少女透明感)", 1],
            ["hiten (hitenkei)", "Hiten (细腻柔光)", 1],
            ["rella", "Rella (圣洁通透神性光)", 1],
            ["morikura en", "森仓圆 (柔和清新系)", 1],
            ["cogecha", "焦茶 (复古暖调插画)", 1],
            ["redjuice", "redjuice (未来科幻机能风)", 1],
            ["shiratama (shiratamaco)", "しらたま (软萌糖果色)", 1],
        ],
    },
]

_WORD_UNDERSCORE_RE = re.compile(r"(?<=[a-z0-9\)\]])_(?=[a-z0-9\(\[])")
_SCORE_TAG_RE = re.compile(r"^score_\d")


def normalize_anima_tag(raw_tag: str) -> str:
    """Convert Danbooru underscore tag to Anima space format, preserving score_N and kaomoji."""
    tag = raw_tag.strip().lower()
    if not tag:
        return ""
    if _SCORE_TAG_RE.match(tag):
        return tag
    # Keep pure emoticons/kaomoji untouched (e.g. ^_^, o_o, >_<, ;_;, t_t)
    if len(tag) <= 5 and not any(c.isalnum() for c in tag.replace("_", "")):
        return tag
    if re.fullmatch(r"[^a-z0-9]*[a-z]?_[a-z]?[^a-z0-9]*", tag) and len(tag) <= 5:
        return tag
    # Replace underscores between normal tokens
    return _WORD_UNDERSCORE_RE.sub(" ", tag).replace("_", " ") if re.search(r"[a-z0-9]{2,}", tag) else tag


def clean_field(s: str) -> str:
    return s.replace("\t", " ").replace("\r", "").replace("\n", " ").strip()


def download_csv(url: str, proxy: str | None) -> bytes:
    handlers = []
    if proxy:
        handlers.append(urllib.request.ProxyHandler({"http": proxy, "https": proxy}))
    opener = urllib.request.build_opener(*handlers)
    req = urllib.request.Request(url, headers={"User-Agent": "DimensityAnimaNPU/1.3"})
    with opener.open(req, timeout=60) as resp:
        return resp.read()


def main():
    parser = argparse.ArgumentParser(description="Build offline Anima bilingual tag dictionary")
    parser.add_argument(
        "--out-dir",
        default=str(Path(__file__).resolve().parent.parent / "android-app" / "app" / "src" / "main" / "assets" / "tags"),
    )
    parser.add_argument("--input-csv", default="", help="Optional local danbooru.csv path")
    parser.add_argument("--proxy", default="", help="Optional HTTP proxy, e.g. http://127.0.0.1:7890")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.input_csv and Path(args.input_csv).is_file():
        print(f"Reading local CSV: {args.input_csv}")
        raw_bytes = Path(args.input_csv).read_bytes()
    else:
        print(f"Downloading GPL-3.0 Danbooru Chinese CSV from {BOORU_TAG_CART_URL} ...")
        raw_bytes = download_csv(BOORU_TAG_CART_URL, args.proxy or None)

    text = raw_bytes.decode("utf-8-sig", errors="replace")
    reader = csv.reader(io.StringIO(text))

    # Map normalized tag -> [cat, count, zh, aliases]
    merged: dict[str, list] = {}

    for row in reader:
        if len(row) < 3:
            continue
        raw_tag = row[0].strip()
        if not raw_tag:
            continue
        norm_tag = normalize_anima_tag(raw_tag)
        if not norm_tag:
            continue
        try:
            cat = int(row[1].strip())
        except ValueError:
            cat = 0
        try:
            count = int(row[2].strip())
        except ValueError:
            count = 0

        aliases = clean_field(row[3]) if len(row) >= 4 else ""
        zh = clean_field(row[4]) if len(row) >= 5 else ""

        # Clean redundant quotes or duplicate pipes in zh
        if zh == '""':
            zh = ""
        if aliases == '""':
            aliases = ""

        # Deduplicate keeping higher count and richer zh/aliases
        existing = merged.get(norm_tag)
        if existing is None:
            merged[norm_tag] = [cat, count, zh, aliases]
        else:
            if count > existing[1]:
                existing[0] = cat
                existing[1] = count
            if not existing[2] and zh:
                existing[2] = zh
            if not existing[3] and aliases:
                existing[3] = aliases

    # Overlay Anima-specific official tags (boosting priority and adding clean Chinese)
    for tag, cat, count, zh, aliases in ANIMA_EXTRA_TAGS:
        key = tag.strip().lower()
        existing = merged.get(key)
        if existing is None:
            merged[key] = [cat, count, zh, aliases]
        else:
            existing[0] = cat
            existing[1] = max(existing[1], count)
            if zh:
                existing[2] = zh
            if aliases and aliases not in existing[3]:
                existing[3] = f"{existing[3]},{aliases}".strip(",")

    # Ensure every curated category tag also exists in the main index
    for cat_obj in CURATED_CATEGORIES:
        for tag, zh, cat in cat_obj["tags"]:
            key = tag.strip().lower()
            existing = merged.get(key)
            if existing is None:
                merged[key] = [cat, 500_000, zh, ""]
            elif not existing[2] and zh:
                existing[2] = zh

    # Sort descending by post_count so prefix/substring scan hits popular tags first
    sorted_items = sorted(merged.items(), key=lambda kv: kv[1][1], reverse=True)

    tsv_lines = []
    zh_count = 0
    for tag, (cat, count, zh, aliases) in sorted_items:
        if zh:
            zh_count += 1
        # Keep aliases compact (max 120 chars) to save APK & RAM
        if len(aliases) > 120:
            aliases = aliases[:120].rsplit(",", 1)[0]
        tsv_lines.append(f"{tag}\t{cat}\t{count}\t{zh}\t{aliases}")

    tsv_bytes = ("\n".join(tsv_lines) + "\n").encode("utf-8")
    # Use .bin (not .gz) because Android aapt2 strips the .gz extension from assets/ files
    gz_path = out_dir / "anima_danbooru_zh.bin"
    with gzip.open(gz_path, "wb", compresslevel=9) as f:
        f.write(tsv_bytes)

    cat_path = out_dir / "anima_tag_categories.json"
    cat_path.write_text(json.dumps(CURATED_CATEGORIES, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        f"Done! {len(sorted_items):,} tags ({zh_count:,} with zh) -> "
        f"{gz_path.name}: {gz_path.stat().st_size / 1024 / 1024:.2f} MB "
        f"(raw TSV {len(tsv_bytes) / 1024 / 1024:.2f} MB)"
    )
    print(f"Curated categories: {len(CURATED_CATEGORIES)} groups -> {cat_path.name} ({cat_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
