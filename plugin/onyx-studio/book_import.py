"""Book import pipeline for the Onyx Studio reader.

Turns one source document (TXT / Markdown / EPUB) into a paged book directory:

    <out-dir>/book.json    metadata, reading progress, typography settings
    <out-dir>/pages.json   chapter index + one record per page (text + prompt)
    <out-dir>/source.txt   normalized source text

Standard library only — runs under the engine venv's python (3.8+ compatible).
The host passes the raw document bytes through a payload file so any size or
encoding survives the command line:

    python book_import.py --format txt --payload-file /tmp/x.payload \
        --book-id b-xyz --title "Journey to the West" --author "Wu Cheng’en" --style ink \
        --chars-per-page 800 --out-dir artifacts/studio/books/b-xyz

The last stdout line is a JSON summary document; progress lines go to stderr.
"""
import argparse
import html as html_mod
import json
import os
import posixpath
import re
import sys
import time
import xml.etree.ElementTree as ET
from html.parser import HTMLParser

CHAPTER_RE = re.compile(
    r"^(第[0-9〇零一二两三四五六七八九十百千万]+[回章节部幕卷集]"
    r"|卷[0-9〇零一二两三四五六七八九十百千万]+"
    r"|楔子|序章|序言|自序|前言|导论|后记|尾声|终章|番外)"
    r"([\s：:．.、].*)?$"
)
SENTENCE_RE = re.compile(r"(?<=[。！？!?；;…\n])")
SCENE_KEYWORDS = (
    "山", "水", "天", "月", "风", "云", "雨", "雪", "花", "林", "河", "海", "火", "灯",
    "桥", "船", "马", "剑", "刀", "旗", "城", "殿", "宫", "庙", "洞", "石", "树", "星",
    "夜", "酒", "门", "路", "楼", "窗", "庭", "院", "江湖", "舟", "兵", "将", "帅",
    "僧", "道", "佛", "仙", "怪", "妖", "鬼", "神", "府",
)
AD_LINE_RE = re.compile(
    r"(笔趣阁|www\.|http://|https://|\.com|\.net|\.cc|首发|防盗|请记住|"
    r"最新章节|本书来自|章节错误|精校版|无错版|更多精彩|未完待续|本章未完|点击下一页|继续阅读)"
)
CLASSIC_HINT_RE = re.compile(r"(西游记|红楼梦|水浒传|三国演义|三国志演义|石头记|金瓶梅|聊斋|封神)")

STYLE_PRESETS = {
    "ink": {
        "zh": "古典水墨",
        "classical": "ancient Chinese classical setting, Ming-dynasty clothing and architecture",
        "suffix": "Traditional Chinese ink-wash painting (shui-mo), expressive brush strokes, misty negative space, muted ink tones with one accent color, rice paper texture, no text, no watermark",
    },
    "cinematic": {
        "zh": "写实电影感",
        "classical": "ancient Chinese classical setting, period-accurate costume and architecture",
        "suffix": "photorealistic cinematic film still, dramatic volumetric lighting, shallow depth of field, 35mm, rich color grading, highly detailed, no text, no watermark",
    },
    "storybook": {
        "zh": "插画绘本",
        "classical": "",
        "suffix": "warm storybook illustration, soft painterly brushwork, gentle palette, cozy lighting, hand-drawn texture, no text, no watermark",
    },
    "minimal": {
        "zh": "极简图形",
        "classical": "",
        "suffix": "minimalist flat illustration, clean geometry, limited palette, generous negative space, elegant composition, no text, no watermark",
    },
}

PUNCT_END = tuple("。！？!?…”’」』）)；;：:—..")

# ------------------------------------------------------------ scene typing
# A top-illustrator pass over each page: classify what kind of picture the
# page wants (campaign map / battlefield / scene), pick the few sentences
# that actually carry the picture, and anchor recurring characters with
# their remembered looks so faces and gear stay consistent across chapters.

META_NARRATION_RE = re.compile(r"(却说|话说|且说|不在话下|且听下回分解|毕竟.{0,12}如何|看官|未知后事)")
MAP_STRONG_RE = re.compile(r"(兵分[一二三四五六七八九十百]+路|分兵|行军图|进军图|山河地理图|地图)")
MOVEMENT_RE = re.compile(
    r"(杀奔|攻打|进攻|进兵|进军|退兵|撤兵|收兵|起兵|兴兵|引兵|领兵|提兵|统兵|率兵|屯兵|驻扎|下寨|扎寨|"
    r"安营|拔寨|劫寨|劫营|偷营|渡江|渡河|过江|渡口|兵临|围城|攻城|破城|取城|夺关|抢关|把关|守把|守住|"
    r"断后|伏兵|埋伏|抄路|抄小路|小路|合兵|会师|接应|粮草|火攻|水淹|直捣|直取|杀到|追赶|奔逃)")
GEO_SUFFIX_RE = re.compile(r"[\u4e00-\u9fff]{1,3}(?=州|郡|县|关|城|寨|渡|津|山|岭|峰|谷|口|桥)")
BATTLE_RE = re.compile(
    r"(厮杀|大战|交战|交锋|会战|挑战|搦战|迎敌|接战|混战|掩杀|擂鼓|呐喊|叫阵|一戟|一刀|一枪|一鞭|"
    r"战三十|战五十|战到|不分胜负|拍马|挺枪|提刀|抡刀|纵马)")

COMPOSITION_HINTS = {
    "map": (
        "ancient Chinese campaign map composition, high bird's-eye view of the theater of war, "
        "ink-painted mountains, rivers, mountain passes and walled cities, bold red route arrows "
        "tracing the troop movements, small banner markers for each army, aged parchment, "
        "strategic overview"
    ),
    "battle": (
        "wide battlefield composition, two armies clashing in the middle ground, "
        "the focal duel large in the foreground, dust, banners and spears, dynamic low angle"
    ),
}

# ------------------------------------------------------------ cast memory

# Classical novels arrive in either simplified or traditional Chinese. All
# detection runs on a normalized copy (1:1 char translate, length preserved);
# the display text keeps the original script.
T2S_FROM = (
    "說話語問嘆罵讚稟殺廝戰鋒敵陣馬槍縱掄搗趕進興領統駐紮營臨圍奪關搶斷後會"
    "師應糧圖縣嶺橋雲燈劍宮廟樹樓門將帥頭長懸執騎卻聽夢體萬條鐵渾齒釘靈孫淨"
    "觀薩國羅漢鶴龍鳳麼裡邊兒幾開間隨難聲響顯險氣風飛烏鴉灣灘島濟淵疊巒嶽峽"
    "鎮驛臺閣車艦纜幟帶絲綿繡緞銀銅鋼錢盤壺詩書畫筆紙硯燭蠟帳氈錫禪缽惱癡聰"
    "頑潑賢聖竅鴛鴦鶯鷹魚龜貝員幫制"
    "這敗見來與當傳們對個東場為種鐘點誰遠運過還連遲陽陰顧餘養驚鬥髮雙鳥獸"
    "價儀護讓變買賣費財貧貴雜離電霧頂題額顏願類飯館驗內鬆麗義樂釋齋圓嚴賀"
    "憂愛勞選憶懷擔據擊損億穩隱燒熱牽猶獲環發續棄榮構標機櫃歷毀獨獎獵瓊產"
    "畝盡礦碼禱穀節簡紅約級純細紹紡經維網緣總織壞攝數舊輸暫術衛裝製複覺覽"
    "訓訊記詞試認課談請論諸講謝證識議讀豐貓賓質趙跡較輕輛軟輪輯農達違遞郵"
    "鄉醫釀順須誤調負徵憲歐曉曉閱隊際雞鬧溫溝滾滿爺獅豬賴賽軌輩轉辦動務勝"
    "勛勸佈併佔著時歲謂喚惡齊聞濁罷張臘鎧鱗閉"
)
T2S_TO = (
    "说话语问叹骂赞禀杀厮战锋敌阵马枪纵抡捣赶进兴领统驻扎营临围夺关抢断后会"
    "师应粮图县岭桥云灯剑宫庙树楼门将帅头长悬执骑却听梦体万条铁浑齿钉灵孙净"
    "观萨国罗汉鹤龙凤么里边儿几开间随难声响显险气风飞乌鸦湾滩岛济渊叠峦岳峡"
    "镇驿台阁车舰缆帜带丝绵绣缎银铜钢钱盘壶诗书画笔纸砚烛蜡帐毡锡禅钵恼痴聪"
    "顽泼贤圣窍鸳鸯莺鹰鱼龟贝员帮制"
    "这败见来与当传们对个东场为种钟点谁远运过还连迟阳阴顾余养惊斗发双鸟兽"
    "价仪护让变买卖费财贫贵杂离电雾顶题额颜愿类饭馆验内松丽义乐释斋圆严贺"
    "忧爱劳选忆怀担据击损亿稳隐烧热牵犹获环发续弃荣构标机柜历毁独奖猎琼产"
    "亩尽矿码祷谷节简红约级纯细绍纺经维网缘总织坏摄数旧输暂术卫装制复觉览"
    "训讯记词试认课谈请论诸讲谢证识议读丰猫宾质赵迹较轻辆软轮辑农达违递邮"
    "乡医酿顺须误调负征宪欧晓晓阅队际鸡闹温沟滚满爷狮猪赖赛轨辈转办动务胜"
    "勋劝布并占着时岁谓唤恶齐闻浊罢张腊铠鳞闭"
)
assert len(T2S_FROM) == len(T2S_TO)
T2S_TABLE = str.maketrans(T2S_FROM, T2S_TO)


def analysis_text(text: str) -> str:
    """Normalized copy used by all detection regexes; original script is
    kept for display and for the scene text that goes into prompts."""
    return text.translate(T2S_TABLE)

SPEECH_NAME_RE = re.compile(
    r'([\u4e00-\u9fff]{2,4})(?=(?:说道|喝道|笑道|怒道|叹道|问道|答道|骂道|赞道|禀道|吟道|诵道|念道|言道'
    r'|(?<![声高])叫道|(?<!声)喊道'
    r'|(?<![说笑喝怒问答骂赞禀叹叫哭喊吟诵念言亦却复又])道|曰)[，。：:！？」』"\'）])')
ACTION_NAME_RE = re.compile(
    r"([\u4e00-\u9fff]{2,4})(?=大怒|大惊|大喜|大笑|大叫|拍案|拍马|挺枪|提刀|提枪|抡刀|舞刀|纵马|下马|上马|出阵|搦战|出马|退兵|直取)")
FEATURE_RE = re.compile(
    r"(面如|面若|生得|生的|身长|身高|身披|身穿|头戴|手持|手提|手使|手拿|腰悬|腰系|胯下|坐下|骑一匹|使一|拿一|掣|执一)"
    r"([\u4e00-\u9fff0-9]{2,14})")
# Generic titles, collective nouns and narration glue: they appear next to
# speech verbs but do not name one consistent person, so they must not enter
# the cast memory.
NAME_STOPWORDS = frozenset(
    """众人 两边 一面 一阵 一个 一名 三军 军马 军士 将士 兵士 使者 百姓 小校 诸侯 部将 诸将
    大王 天王 太子 丞相 将军 太守 主公 公子 小姐 夫人 汉子 妇人 女子 和尚 道人 老者 童子
    那怪 这厮 那厮 左右 手下 却说 且说 话说 只见 不知 便是 正是 看官 未知 毕竟 如何
    话表 由此 因此 于是 如此 这里 那里 人马 官军 城中 山中 洞中 门前 关上 阵前 阵后
    二将 众将 二人 二贼 这僧 那僧 老怪 小妖 常言 国王 长老 菩萨 祖师 龙王 土地
    仙人 妖精 天兵 天将 樵夫 那汉 这汉 军官 众僧 唐兵 汉兵 番兵 言罢 盟军 军探""".split()
)


def count_name_mentions(text: str) -> dict:
    counts = {}
    for pattern in (SPEECH_NAME_RE, ACTION_NAME_RE):
        for match in pattern.finditer(text):
            name = match.group(1)
            counts[name] = counts.get(name, 0) + 1
    return counts


def extract_features(text: str, name: str, cap: int = 6) -> list:
    """Look-based descriptors found near a character's name."""
    features = []
    start = 0
    for _ in range(60):
        index = text.find(name, start)
        if index < 0:
            break
        start = index + len(name)
        window = text[index: index + len(name) + 48]
        for match in FEATURE_RE.finditer(window):
            phrase = (match.group(1) + match.group(2))
            # Aspect markers ("提著一颗…") betray a one-off plot action, not
            # a stable look; drop those and trailing speech glue.
            if re.search(r"[了著着]", phrase):
                continue
            phrase = phrase.strip("，。；、！？").rstrip("道來而来之而")
            if len(phrase) >= 4 and phrase not in features:
                features.append(phrase)
        if len(features) >= cap:
            break
    return features[:cap]


def build_character_memory(chapters: list) -> dict:
    """Who recurs in this book, and what do they look like.

    Names come from speech/action anchors (X道 / X大怒); looks come from
    descriptor patterns near the name. Pure heuristics — no LLM, fast enough
    to run on import for a whole novel.
    """
    full_text = analysis_text("\n".join("".join(paragraphs) for _, paragraphs in chapters))
    counts = count_name_mentions(full_text)
    # A real novel repeats a lead hundreds of times; a short fixture or a
    # novella only needs a couple of anchored mentions to earn a cast card.
    min_mentions = 2 if len(full_text) < 20_000 else 4
    # Glue particles inside a span betray narration ("言罢纵马出阵"), not a name.
    glue = "罢之乎者也矣焉哉把被将又"
    candidates = {
        name: count for name, count in counts.items()
        if count >= min_mentions and 2 <= len(name) <= 4
        and name not in NAME_STOPWORDS and not any(ch in glue for ch in name)
    }
    ranked = sorted(candidates, key=lambda name: (-candidates[name], -len(name)))
    kept = []
    for name in ranked:
        # Skip a name that is a substring of an already-kept, comparably
        # frequent name ("行者" under "孙行者").
        if any(name in other and candidates[other] * 0.4 >= candidates[name] for other in kept):
            continue
        kept.append(name)
        if len(kept) >= 24:
            break
    characters = []
    for name in kept:
        characters.append({
            "name": name,
            "mentions": candidates[name],
            "features": extract_features(full_text, name),
        })
    characters.sort(key=lambda item: -item["mentions"])
    return {"version": 1, "characters": characters}


def present_characters(page_text: str, memory, limit: int = 2, feature_cap: int = 2) -> str:
    """Compact cast sheet for the characters that appear on this page.

    Deliberately short: every Chinese character in a prompt is a temptation
    for the image model to paint calligraphy.
    """
    if not memory or not memory.get("characters"):
        return ""
    page = analysis_text(page_text)
    mentions = []
    for item in memory["characters"]:
        name = item["name"]
        if name in page:
            mentions.append((item["mentions"], name, item.get("features") or []))
    if not mentions:
        return ""
    mentions.sort(key=lambda triple: -triple[0])
    picked = []
    for _, name, features in mentions[:limit]:
        if features:
            picked.append(f"{name}（{'，'.join(features[:feature_cap])}）")
        else:
            picked.append(name)
    return "人物：" + "；".join(picked)


def classify_page(page_text: str) -> str:
    """Decide what kind of picture this page wants."""
    text = analysis_text(page_text)
    strong = len(MAP_STRONG_RE.findall(text))
    moves = len(set(MOVEMENT_RE.findall(text)))
    geos = len(set(GEO_SUFFIX_RE.findall(text)))
    battles = len(set(BATTLE_RE.findall(text)))
    if (strong >= 1 and moves >= 2 and geos >= 2) or (moves >= 4 and geos >= 3):
        return "map"
    if battles >= 2:
        return "battle"
    return "scene"


def key_sentences(page_text: str, kind: str = "scene", limit: int = 150) -> str:
    """Pick the few sentences an illustrator would actually paint.

    Salience = visual props + troop movements + combat beats + named speech,
    minus narration glue ("却说", "且听下回分解"), which never makes a picture.
    The sentences come back in normalized (simplified) script: prompts are
    internal, and one script keeps the cast sheet and scene text consistent.
    """
    page_text = analysis_text(page_text)
    sentences = [s.strip() for s in SENTENCE_RE.split(page_text) if len(s.strip()) >= 10]
    scored = []
    for sentence in sentences:
        hits = sum(1 for keyword in SCENE_KEYWORDS if keyword in sentence)
        score = float(hits)
        if kind == "map":
            score += 3 * len(MOVEMENT_RE.findall(sentence)) + len(GEO_SUFFIX_RE.findall(sentence))
        if kind == "battle":
            score += 3 * len(BATTLE_RE.findall(sentence)) + 2 * len(MOVEMENT_RE.findall(sentence))
        if META_NARRATION_RE.search(sentence):
            score -= 4
        length_score = 1.0 if 12 <= len(sentence) <= 70 else 0.4
        scored.append((score * length_score, sentence))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    picked = []
    total = 0
    max_sentences = 3 if kind == "scene" else 2
    budget = limit if kind == "scene" else 110
    for score, sentence in scored:
        if score <= 0 or len(picked) >= max_sentences:
            break
        if total + len(sentence) > budget:
            continue
        # Quote brackets read as inscriptions; drop them.
        picked.append(re.sub(r"[「」『』」『]", "", sentence).rstrip("。，；！？、）"))
        total += len(sentence)
    if not picked and sentences:
        picked = [sentences[0][:80]]
    if not picked:
        picked = [page_text[:80]]
    return "，".join(sentence.rstrip("。，；！？、」』）") for sentence in picked)


# ----------------------------------------------------------------- decoding

def decode_text(raw: bytes) -> str:
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


# -------------------------------------------------------------- txt / md

def normalize_text(text: str) -> str:
    text = text.replace("\ufeff", "").replace("\r\n", "\n").replace("\r", "\n")
    lines = []
    for line in text.split("\n"):
        line = line.strip().replace("\u3000", " ").strip()
        if not line:
            lines.append("")
            continue
        if AD_LINE_RE.search(line) and len(line) < 60 and not CHAPTER_RE.match(line):
            continue
        lines.append(line)
    return "\n".join(lines)


def merge_wrapped_lines(text: str) -> list:
    """Join hard-wrapped Chinese lines back into paragraphs."""
    paragraphs = []
    buffer = ""
    for line in text.split("\n"):
        if not line:
            if buffer:
                paragraphs.append(buffer)
                buffer = ""
            continue
        if CHAPTER_RE.match(line) and len(line) < 60:
            if buffer:
                paragraphs.append(buffer)
                buffer = ""
            paragraphs.append(line)
            continue
        if buffer:
            buffer += line
        else:
            buffer = line
        if line.endswith(PUNCT_END) or len(line) > 200:
            paragraphs.append(buffer)
            buffer = ""
    if buffer:
        paragraphs.append(buffer)
    return paragraphs


def split_markdown(text: str) -> list:
    chapters = []
    title = ""
    buffer = []
    for line in text.split("\n"):
        match = re.match(r"^(#{1,3})\s+(.*)$", line)
        if match:
            if buffer:
                chapters.append((title, list(buffer)))
                buffer = []
            title = match.group(2).strip() or "Untitled"
        else:
            buffer.append(line)
    if buffer:
        chapters.append((title, list(buffer)))
    return [(t or "Untitled", ps) for t, ps in chapters if "".join(ps).strip()]


# ------------------------------------------------------------------- epub

class BodyText(HTMLParser):
    BLOCKS = {"p", "h1", "h2", "h3", "h4", "h5", "h6", "li", "blockquote", "div", "section", "tr"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.paragraphs = []
        self.title = ""
        self._buffer = ""
        self._in_title = False

    def handle_starttag(self, tag, attrs):
        tag = tag.split(":")[-1].lower()
        if tag in ("h1", "h2", "h3") and not self.title:
            self._in_title = True
        elif tag == "br":
            self.flush()

    def handle_endtag(self, tag):
        tag = tag.split(":")[-1].lower()
        if self._in_title and tag in ("h1", "h2", "h3"):
            self._in_title = False
        if tag in self.BLOCKS:
            self.flush()

    def handle_data(self, data):
        text = data.strip()
        if not text:
            return
        if self._in_title:
            self.title = (self.title + " " + text).strip()
            return
        self._buffer += text

    def flush(self):
        if self._buffer.strip():
            self.paragraphs.append(self._buffer.strip())
        self._buffer = ""


def epub_documents(raw: bytes):
    """Yield (chapter_title_hint, paragraphs) per spine document."""
    import io
    import zipfile

    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        container = ET.fromstring(archive.read("META-INF/container.xml"))
        rootfile = container.find(".//{*}rootfile")
        opf_path = rootfile.get("full-path")
        opf_dir = posixpath.dirname(opf_path)
        opf = ET.fromstring(archive.read(opf_path))
        manifest = {}
        for item in opf.findall(".//{*}manifest/{*}item"):
            manifest[item.get("id")] = (item.get("href"), item.get("media-type", ""))
        book_title = opf.findtext(".//{*}title") or ""
        spine_ids = [ref.get("idref") for ref in opf.findall(".//{*}spine/{*}itemref")]
        for index, idref in enumerate(spine_ids):
            entry = manifest.get(idref)
            if entry is None:
                continue
            href, media_type = entry
            if media_type and "html" not in media_type and "xml" not in media_type:
                continue
            doc_path = posixpath.normpath(posixpath.join(opf_dir, href)) if opf_dir else posixpath.normpath(href)
            try:
                doc_raw = archive.read(doc_path)
            except KeyError:
                continue
            parser = BodyText()
            try:
                parser.feed(decode_text(doc_raw))
                parser.close()
            except Exception:
                continue
            parser.flush()
            paragraphs = [p for p in parser.paragraphs if len(p) > 0]
            if not paragraphs:
                continue
            hint = parser.title or os.path.splitext(posixpath.basename(doc_path))[0]
            yield book_title, index, hint, paragraphs


def split_epub(raw: bytes, book_title: str) -> list:
    chapters = []
    for default_title, index, hint, paragraphs in epub_documents(raw):
        clean = html_mod.unescape(hint).strip() or f"{default_title} {index + 1}"
        if re.fullmatch(r"[0-9]+|chapter[_\-\s]?[0-9]+", clean, re.IGNORECASE):
            clean = f"{default_title} {index + 1}" if default_title else clean
        chapters.append((clean[:60], paragraphs))
    return chapters


# ------------------------------------------------------------- pagination

def split_long(paragraph: str, limit: int) -> list:
    if len(paragraph) <= limit:
        return [paragraph]
    pieces = [p for p in SENTENCE_RE.split(paragraph) if p]
    chunks = []
    buffer = ""
    for piece in pieces:
        if len(piece) > limit:
            if buffer:
                chunks.append(buffer)
                buffer = ""
            for offset in range(0, len(piece), limit):
                chunks.append(piece[offset:offset + limit])
            continue
        if buffer and len(buffer) + len(piece) > limit:
            chunks.append(buffer)
            buffer = piece
        else:
            buffer += piece
    if buffer:
        chunks.append(buffer)
    return chunks


def paginate(paragraphs: list, limit: int) -> list:
    pages = []
    current = []
    length = 0
    for paragraph in paragraphs:
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        for chunk in split_long(paragraph, limit):
            if current and length + len(chunk) > limit:
                pages.append(current)
                current = []
                length = 0
            current.append(chunk)
            length += len(chunk) + 1
    if current:
        pages.append(current)
    return pages


# ---------------------------------------------------------------- prompts

def build_prompt(page_text: str, chapter_title: str, style_id: str, classical: bool,
                 memory=None, kind: str = "scene") -> str:
    """Scene-only prompt. Chapter titles are deliberately excluded: image
    models love rendering any text they are given as calligraphy.

    Order: composition hint (map/battle) → cast sheet (remembered looks) →
    the key sentences → classical anchor → style suffix.
    """
    style = STYLE_PRESETS.get(style_id, STYLE_PRESETS["ink"])
    # The anti-text guard leads AND trails: prompts carry Chinese scene text,
    # and image models love turning it into calligraphy unless told twice.
    parts = ["wordless illustration, no text, no lettering, no calligraphy"]
    composition = COMPOSITION_HINTS.get(kind)
    if composition:
        parts.append(composition)
    cast = present_characters(page_text, memory)
    if cast:
        parts.append(cast)
    parts.append(key_sentences(page_text, kind))
    if classical and style["classical"]:
        parts.append(style["classical"])
    parts.append(style["suffix"])
    return ", ".join(parts)


# ------------------------------------------------------------------- main

def run(args) -> dict:
    if args.reanalyze and args.format == "epub":
        raise ValueError("EPUB 源文未保留，无法重写提示词；请重新导入原文件")
    raw = open(args.payload_file, "rb").read()
    if args.format == "epub":
        raw_text = ""
        try:
            chapters = split_epub(raw, args.title)
        except Exception as error:
            raise ValueError(f"Could not parse EPUB ({error}). Check whether the file is encrypted or damaged.") from error
        if not chapters:
            raise ValueError("No readable content was found in the EPUB spine.")
        classical = bool(args.title and CLASSIC_HINT_RE.search(args.title)) or any(
            "第" in title and "回" in title for title, _ in chapters[:8])
    else:
        raw_text = decode_text(raw)
        normalized = normalize_text(raw_text)
        if args.format == "md":
            chapters = split_markdown(normalized)
            classical = bool(args.title and CLASSIC_HINT_RE.search(args.title))
        else:
            paragraphs = merge_wrapped_lines(normalized)
            chapters = []
            current_title = "Opening"
            current = []
            for paragraph in paragraphs:
                if CHAPTER_RE.match(paragraph) and len(paragraph) < 60:
                    if current:
                        chapters.append((current_title, current))
                    current_title = paragraph
                    current = []
                else:
                    current.append(paragraph)
            if current:
                chapters.append((current_title, current))
            chapters = [(t, ps) for t, ps in chapters if sum(len(p) for p in ps) > 0]
            if not chapters:
                raise ValueError("No chapters were found. Check the encoding or try Markdown or EPUB.")
            heading_hits = sum(1 for title, _ in chapters if CHAPTER_RE.match(title))
            classical = bool(args.title and CLASSIC_HINT_RE.search(args.title)) or heading_hits >= 2

    # Cast memory + per-page prompts. Pagination never depends on the prompt
    # pass, so reanalyzing an imported book reproduces the same pages.
    memory = build_character_memory(chapters)

    pages = []
    chapter_index = []
    for index, (title, paragraphs) in enumerate(chapters):
        first_page = len(pages)
        for page_paragraphs in paginate(paragraphs, args.chars_per_page):
            text = "\n".join(page_paragraphs)
            kind = classify_page(text)
            pages.append({
                "chapter": index,
                "chapterTitle": title,
                "text": text,
                "kind": kind,
                "prompt": build_prompt(text, title, args.style, classical, memory, kind),
                "image": None,
            })
        chapter_index.append({"index": index, "title": title, "firstPage": first_page})

    char_count = sum(len(page["text"]) for page in pages)
    if char_count == 0:
        raise ValueError("The parsed document is empty.")

    book_id = args.book_id
    os.makedirs(args.out_dir, exist_ok=True)

    # Reanalyze mode: the payload IS this book's own source.txt. Keep the
    # images already generated (when pagination did not shift) and the
    # reader's progress, settings and cover.
    previous_meta = None
    images_kept = 0
    if args.reanalyze:
        try:
            with open(os.path.join(args.out_dir, "book.json"), encoding="utf-8") as handle:
                previous_meta = json.load(handle)
        except (OSError, ValueError):
            previous_meta = None
        try:
            with open(os.path.join(args.out_dir, "pages.json"), encoding="utf-8") as handle:
                previous_pages = json.load(handle).get("pages") or []
        except (OSError, ValueError):
            previous_pages = []
        same_layout = (
            previous_meta is not None
            and previous_meta.get("charsPerPage") == args.chars_per_page
            and len(previous_pages) == len(pages)
        )
        if same_layout:
            for page, old in zip(pages, previous_pages):
                if old.get("image"):
                    page["image"] = old["image"]
                    images_kept += 1

    if args.reanalyze:
        if not os.path.exists(os.path.join(args.out_dir, "source.txt")):
            raise ValueError("reanalyze 需要书籍目录里已有的 source.txt")
    elif raw_text:
        with open(os.path.join(args.out_dir, "source.txt"), "w", encoding="utf-8") as handle:
            handle.write(raw_text)
    else:
        with open(os.path.join(args.out_dir, "source.txt"), "w", encoding="utf-8") as handle:
            handle.write(f"[binary source: {args.format}, {len(raw)} bytes]")
    with open(os.path.join(args.out_dir, "characters.json"), "w", encoding="utf-8") as handle:
        json.dump(memory, handle, ensure_ascii=False)
    with open(os.path.join(args.out_dir, "pages.json"), "w", encoding="utf-8") as handle:
        json.dump({"chapters": chapter_index, "pages": pages}, handle, ensure_ascii=False)
    now_ms = int(time.time() * 1000)
    meta = {
        "id": book_id,
        "title": args.title or "Untitled",
        "author": args.author or "",
        "format": args.format,
        "style": args.style,
        "classical": classical,
        "charsPerPage": args.chars_per_page,
        "pageCount": len(pages),
        "chapterCount": len(chapters),
        "charCount": char_count,
        "createdAtMs": now_ms,
        "updatedAtMs": now_ms,
        "progress": {"lastPage": 0},
        "settings": {
            "theme": "paper",
            "fontSize": 19,
            "lineHeight": 1.9,
            "serif": "song",
            "autoIllustrate": True,
            "aheadCount": 2,
        },
    }
    if previous_meta is not None:
        # Reader state survives a prompt rewrite; computed fields (counts,
        # style, charsPerPage) stay fresh.
        preserved = {
            key: previous_meta[key]
            for key in ("progress", "settings", "createdAtMs", "cover", "illustrated")
            if key in previous_meta
        }
        meta = {**meta, **preserved}
    with open(os.path.join(args.out_dir, "book.json"), "w", encoding="utf-8") as handle:
        json.dump(meta, handle, ensure_ascii=False)
    return {
        "ok": True,
        "bookId": book_id,
        "title": meta["title"],
        "pageCount": len(pages),
        "chapterCount": len(chapters),
        "charCount": char_count,
        "classical": classical,
        "characterCount": len(memory["characters"]),
        "imagesKept": images_kept,
        "reanalyzed": bool(args.reanalyze),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--format", choices=("txt", "md", "epub"), required=True)
    parser.add_argument("--payload-file", required=True)
    parser.add_argument("--book-id", required=True)
    parser.add_argument("--title", default="Untitled")
    parser.add_argument("--author", default="")
    parser.add_argument("--style", choices=tuple(STYLE_PRESETS), default="ink")
    parser.add_argument("--chars-per-page", type=int, default=800)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--reanalyze", action="store_true",
                        help="rewrite prompts for an existing book dir; keeps images, progress, settings")
    args = parser.parse_args()
    try:
        summary = run(args)
    except Exception as error:  # user-facing diagnostics travel as one JSON line
        print(json.dumps({"ok": False, "error": str(error)}, ensure_ascii=False))
        return 1
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
