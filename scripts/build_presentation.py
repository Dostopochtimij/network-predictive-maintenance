"""Build docs/presentation.pptx from the course template and docs/presentation.pdf from the same slides.

The template (Google Slides export) has no placeholders, so template slides are cloned and their
shapes are filled by name. The PDF is rendered from the built PPTX (shape geometry, fills, fonts)
to HTML and printed with headless Edge, because PowerPoint/LibreOffice are not required.

Run: python scripts/build_presentation.py [--template PATH]
"""

from __future__ import annotations

import argparse
import copy
import html
import re
import sys
from pathlib import Path

from lxml import etree
from PIL import Image
from pptx import Presentation
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_report_pdf import BUILD, html_to_pdf  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
FIG = DOCS / "figures"
DEFAULT_TEMPLATE = ROOT.parent / "lections" / "Урок 82. Итоговая аттестация" / "шаблон презентации.pptx"
R_EMBED = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed"

# template slide indexes (0-based) and the shape ids used on them
TITLE, TWO_COLUMNS, THREE_PANELS, TEXT_IMAGE, KPI_IMAGE_BOTTOM, KPI_IMAGE_TOP, THESIS, THANKS = 0, 1, 2, 3, 4, 5, 9, 10

SLIDES = [
    {
        "template": TITLE,
        "text": {
            15: (["ПРОГНОЗ ОТКАЗА КОММУТАТОРА ЗА 7 СУТОК"], 40),
            16: (["Итоговая аттестация · Инженер-архитектор ИИ", "Predictive Maintenance · D-Link DES / TP-Link T2600G, T2700G · К. Феденко"], 24),
        },
    },
    {
        "template": TWO_COLUMNS,
        "text": {
            24: (["ЗАДАЧА И ТРЕБОВАНИЯ"], None),
            25: (["Бизнес-задача"], 24),
            26: ([
                "• 500 площадок: DES-1100/1210/1228/3052/3200, T2600G, T2700G",
                "• Отказ — 24–48 абонентов без связи и аварийный выезд",
                "• Цель: по SNMP/syslog предупредить об отказе **за ≤ 7 суток**",
                "• Класс «отказ» — 0.4 % устройство-суток",
                "• Предвестники: флапы, штормы, КЗ/обрыв, грозы, STP, CPU, нагрев, оптика",
            ], 24),
            27: (["Метрики успеха"], 24),
            28: ([
                "• **Recall ≥ 0.85** — не пропустить отказ",
                "• **FPR < 0.15** — не перегрузить NOC",
                "• **Инференс < 50 мс**, режим реального времени",
                "• Стоимость ошибок FN:FP = 10:1 — выбор точки внутри ограничений",
                "• PR-AUC — метрика HPO при дисбалансе классов",
                "• Доля отказов, предупреждённых тревогой",
            ], 24),
        },
    },
    {
        "template": KPI_IMAGE_BOTTOM,
        "text": {67: (["АРХИТЕКТУРА РЕШЕНИЯ"], None)},
        "remove": [68, 69, 70, 71, 72],
        "image": (66, FIG.parent / "architecture.png", (0.62, 1.5, 18.77, 9.15)),
    },
    {
        "template": TEXT_IMAGE,
        "text": {
            56: (["ДАННЫЕ И ПРИЗНАКИ"], None),
            57: (["Синтетический парк"], 24),
            58: ([
                "• Публичных меток отказов коммутаторов нет → генератор",
                "• Реальная погода (Open-Meteo) и даташиты (scraping)",
                "• 5 механизмов: БП, перегрев, гроза, SFP, внезапный",
                "• 197 087 суточных показаний 588 устройств, 108 заявок",
                "• Грязь поллера: 727 дублей, 31 написание моделей, −128 °C",
                "• 41 признак: окна 7/30 суток, индексы здоровья, счётчик аномалий",
            ], 24),
        },
        "image": (55, FIG / "01_feature_auc.png", (10.17, 1.78, 9.23, 8.84)),
    },
    {
        "template": KPI_IMAGE_BOTTOM,
        "text": {
            67: (["EDA: ПРЕДВЕСТНИКИ", "ОТКАЗА"], None),
            68: (["Перед отказом БП растут перезагрузки, перед перегревом — температура, перед грозовым пробоем — флапы, перед отказом SFP — падение уровня. Чем больше аномалий, тем выше риск"], 22),
            69: (["12.5×"], 48),
            70: (["чаще выгорание портов в грозовые периоды"], None),
            71: (["66 %"], 48),
            72: (["дней с отказом ≤ 7 суток при ≥ 40 аномалиях за неделю"], None),
        },
        "image": (66, FIG / "01_precursors.png", (0.62, 4.9, 18.77, 5.75)),
    },
    {
        "template": THREE_PANELS,
        "text": {
            39: (["СЛОИ ДАННЫХ И НАХОДКИ"], None),
            44: (["Слои PostgreSQL"], 24),
            45: ([
                "• **raw** — immutable, load_batches (md5)",
                "• **cleaned** — журнал 26 шагов, качество 99.6 → 99.8 %",
                "• **features** — окна, тренды, метка",
                "• **enriched** — даташиты, погода, индексы здоровья",
                "• **feature_store** — реестр 41 признака, SQL backfill",
                "• **mart** — надёжность моделей, опережение тревог",
            ], 22),
            40: (["Выбросы — это сигнал"], 24),
            41: (["Всплески флапов и CRC перед отказом помечаются, а не удаляются. Структурные пропуски (нет датчика, нет DDM) — флаги, а не импутация"], 22),
            42: (["Без утечек"], 24),
            43: (["Split и CV по устройствам, порог по OOF train, одна функция признаков в batch и online (история 36 суток)"], 22),
        },
    },
    {
        "template": TWO_COLUMNS,
        "text": {
            24: (["FEATURE STORE И KAFKA"], None),
            25: (["Offline + Online"], 24),
            26: ([
                "• PostgreSQL: реестр и таблица устройство × сутки",
                "• SQL: backfill_offline(), get_feature_history()",
                "• Redis: вектор 41 признака + история 36 суток",
                "• Python API: get_features, push_reading, materialize",
                "• Scraping dlink.ru / tp-link.com, Open-Meteo",
            ], 24),
            27: (["Потоковая обработка"], 24),
            28: ([
                "• Producer из БД: ключ SW-xxxx, 3 партиции, async, повторы",
                "• Consumer group ×2: **commit только после записи в PG + Redis**",
                "• DLQ, ремонт глюков SNMP, идемпотентность",
                "• Тревоги в noc.alerts с подсистемой, тишина 7 суток",
                "• Январь: 15 503 сообщения, 5 → DLQ, 263 тревоги",
            ], 24),
        },
    },
    {
        "template": KPI_IMAGE_BOTTOM,
        "text": {
            67: (["ЭКСПЕРИМЕНТЫ:", "BASELINE + 3 АЛГОРИТМА"], None),
            68: (["LR · Random Forest · LightGBM · MLP. RandomizedSearchCV × GroupKFold(5) по устройствам. Порог: Recall/FPR на худшем фолде OOF, затем минимум стоимости"], 22),
            69: (["0.667"], 48),
            70: (["CV PR-AUC лучшей модели (RF + HPO)"], None),
            71: (["2 / 8"], 48),
            72: (["конфигурации выполнимы на худшем фолде"], None),
        },
        "image": (66, FIG / "03_experiments_comparison.png", (0.62, 4.9, 18.77, 5.75)),
    },
    {
        "template": TWO_COLUMNS,
        "text": {
            24: (["ГИПОТЕЗЫ И A/B-ТЕСТ"], None),
            25: (["Гипотезы (α = 0.05)"], 24),
            26: ([
                "• **H1 ✘** инженерные признаки: CV 0.58 → 0.67, на test CI ΔPR-AUC ∋ 0",
                "• **H2 ✘** LightGBM хуже LR: ΔPR-AUC −0.09, CI < 0",
                "• **H3 ✔** OOF-порог против 0.5: Recall 0.37 → 0.95",
                "• **H4 ✘** веб-обогащение: CV 0.6665 против 0.6667",
                "Вывод: главный рычаг — порог под бизнес-цели",
            ], 24),
            27: (["План A/B"], 24),
            28: ([
                "• Контроль: правило anomaly_count_7d ≥ 4 (status quo)",
                "• Тест: RF + HPO, рандомизация site_id % 2",
                "• Основная метрика: стоимость ошибок по устройствам",
                "• Данные: Kafka, noc.alerts, заявки service desk",
                "• Нужно ≈ 63 отказа на группу (MDE Recall 0.05)",
                "• Офлайн-прокси: FPR 0.46 → 0.09, p ≈ 0",
            ], 24),
        },
    },
    {
        "template": KPI_IMAGE_TOP,
        "text": {
            82: (["ФИНАЛЬНАЯ МОДЕЛЬ:", "RF + HPO, ПОРОГ 0.0011"], None),
            83: (["Пойманы 19 из 19 отказов test, медиана опережения 25 суток; 6 FN — на 4–7 сутки до отказа. Январь 2026: 5 из 5 отказов, FPR 0.044. CI — bootstrap по устройствам"], 22),
            84: (["0.954"], 48),
            85: (["Recall (цель ≥ 0.85)"], None),
            86: (["0.097"], 48),
            87: (["FPR (цель < 0.15)"], None),
        },
        "image": (81, FIG / "04_final_curves.png", (0.62, 2.0, 18.77, 6.4)),
    },
    {
        "template": KPI_IMAGE_BOTTOM,
        "text": {
            67: (["ОБЪЯСНИМОСТЬ И", "ПОДСКАЗКА ПОДСИСТЕМЫ"], None),
            68: (["Главные признаки — флапы портов, потери опроса, индексы здоровья питания и портов. Тревога NOC называет подсистему: БП и оптика 100 %, порты 93 %, перегрев 51 % (без даташита 9 %)"], 22),
            69: (["18 мс"], 48),
            70: (["p95 инференса модели (цель < 50 мс)"], None),
            71: (["22 мс"], 48),
            72: (["p95 API в Docker с чтением Redis"], None),
        },
        "image": (66, FIG / "04_importance_trajectories.png", (0.62, 4.9, 18.77, 5.75)),
    },
    {
        "template": TWO_COLUMNS,
        "text": {
            24: (["API, DOCKER, КАЧЕСТВО"], None),
            25: (["Сервис"], 24),
            26: ([
                "• FastAPI: /predict, /predict/reading, /predict/batch, /fleet/top-risk",
                "• Pydantic: физические диапазоны, extra=forbid, без NaN",
                "• Docker Compose: 9 сервисов, профили pipeline / streaming",
                "• Образ python:3.13-slim, non-root, healthcheck",
            ], 24),
            27: (["Мониторинг и тесты"], 24),
            28: ([
                "• /monitoring/metrics: latency, alert rate, поток",
                "• /monitoring/drift: PSI по 1000 запросам",
                "• Находка: PSI видит погоду (январь 2026 холоднее на 8.5 °C) → сравнение с тем же сезоном",
                "• 146 тестов (unit + integration), покрытие 85 %",
            ], 24),
        },
    },
    {
        "template": THESIS,
        "text": {
            158: (["ЦЕННОСТЬ СОЗДАЁТ ПОРОГ ПОД БИЗНЕС-ОГРАНИЧЕНИЯ: ПРИ ПОРОГЕ 0.5 МОДЕЛЬ МОЛЧИТ В 63 % ПРЕДАВАРИЙНЫХ СУТОК, ПРИ OOF-ПОРОГЕ — ЛИШЬ В 5 %"], 38),
            159: (["— итог проверки гипотез H1–H4"], 24),
        },
    },
    {
        "template": TWO_COLUMNS,
        "text": {
            24: (["ВЫВОДЫ И РЕКОМЕНДАЦИИ"], None),
            25: (["Ограничения"], 24),
            26: ([
                "• Данные синтетические, частота отказов завышена",
                "• 19 тестовых отказов → широкие интервалы",
                "• Precision 3.6 %: цена Recall ≥ 0.85 при 0.4 % отказов",
                "• Внезапные отказы без предвестников не видны",
            ], 24),
            27: (["Дальше"], 24),
            28: ([
                "• Подключить Zabbix и service desk, дообучить на 6–12 мес.",
                "• Онлайн A/B по плану, лимит тревог по ёмкости NOC",
                "• Дрейф телеметрии против того же сезона + онлайн-Recall",
                "• Прогноз на уровне порта, регрессия срока до отказа",
            ], 24),
        },
    },
    {"template": THANKS, "text": {170: (["СПАСИБО", "ЗА ВНИМАНИЕ"], None)}},
]

PAGE_NUMBER_IDS = {TWO_COLUMNS: 29, THREE_PANELS: 46, TEXT_IMAGE: 59, KPI_IMAGE_BOTTOM: 73, KPI_IMAGE_TOP: 88, THESIS: 160}


# --------------------------------------------------------------------------- PPTX


def clone_slide(prs, source):
    slide = prs.slides.add_slide(prs.slide_layouts[0])
    for shape in list(slide.shapes):
        shape._element.getparent().remove(shape._element)
    if source._element.cSld.bg is not None:
        slide._element.cSld.insert(0, copy.deepcopy(source._element.cSld.bg))
    rid_map = {}
    for rid, rel in source.part.rels.items():
        if "image" in rel.reltype:
            rid_map[rid] = slide.part.relate_to(rel.target_part, rel.reltype)
    for element in source.shapes._spTree.iterchildren():
        if etree.QName(element).localname in ("nvGrpSpPr", "grpSpPr"):
            continue
        clone = copy.deepcopy(element)
        for node in clone.iter():
            if node.get(R_EMBED) in rid_map:
                node.set(R_EMBED, rid_map[node.get(R_EMBED)])
        slide.shapes._spTree.append(clone)
    return slide


def find_shape(slide, shape_id: int):
    suffix = f";{shape_id};"
    return next(s for s in slide.shapes if suffix in s.name)


def set_text(shape, lines: list[str], size: float | None = None) -> None:
    """Replace text keeping the template paragraph/run formatting; **bold** segments are supported."""
    body = shape.text_frame._txBody
    first_p = body.find(qn("a:p"))
    p_pr = first_p.find(qn("a:pPr"))
    first_r = first_p.find(qn("a:r"))
    r_pr = first_r.find(qn("a:rPr")) if first_r is not None else None
    for p in body.findall(qn("a:p")):
        body.remove(p)
    for line in lines:
        p = etree.SubElement(body, qn("a:p"))
        if p_pr is not None:
            p.append(copy.deepcopy(p_pr))
        for i, chunk in enumerate(re.split(r"\*\*", line)):
            if not chunk:
                continue
            r = etree.SubElement(p, qn("a:r"))
            rp = copy.deepcopy(r_pr) if r_pr is not None else etree.SubElement(r, qn("a:rPr"))
            if r_pr is not None:
                r.append(rp)
            if size:
                rp.set("sz", str(int(size * 100)))
            if i % 2 == 1:
                rp.set("b", "1")
            etree.SubElement(r, qn("a:t")).text = chunk


def fit_box(image: Path, box: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    left, top, width, height = box
    w, h = Image.open(image).size
    scale = min(width / w, height / h)
    fw, fh = w * scale, h * scale
    return left + (width - fw) / 2, top + (height - fh) / 2, fw, fh


def build_pptx(template: Path, out: Path) -> None:
    prs = Presentation(str(template))
    n_template = len(prs.slides)
    sources = list(prs.slides)
    for number, spec in enumerate(SLIDES, start=1):
        slide = clone_slide(prs, sources[spec["template"]])
        for shape_id, (lines, size) in spec.get("text", {}).items():
            set_text(find_shape(slide, shape_id), lines, size)
        for shape_id in spec.get("remove", []):
            el = find_shape(slide, shape_id)._element
            el.getparent().remove(el)
        if "image" in spec:
            shape_id, path, box = spec["image"]
            old = find_shape(slide, shape_id)._element
            old.getparent().remove(old)
            left, top, width, height = fit_box(path, box)
            pic = slide.shapes.add_picture(str(path), Inches(left), Inches(top), Inches(width), Inches(height))
            pic.name = f"Figure;{shape_id};{path.stem}"
        if spec["template"] in PAGE_NUMBER_IDS:
            set_text(find_shape(slide, PAGE_NUMBER_IDS[spec["template"]]), [str(number)])
    id_list = prs.slides._sldIdLst
    for sld_id in list(id_list)[:n_template]:
        prs.part.drop_rel(sld_id.rId)
        id_list.remove(sld_id)
    out.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out))
    print(f"wrote {out} ({len(prs.slides)} slides)")


# --------------------------------------------------------------------------- PDF via HTML

PX = 96  # CSS px per inch; the 20 x 11.25 in slide becomes 1920 x 1080 px
FONT_STACKS = {
    "Montserrat SemiBold": ("Montserrat, 'Segoe UI Semibold', 'Segoe UI', Arial, sans-serif", 600),
    "Montserrat": ("Montserrat, 'Segoe UI', Arial, sans-serif", 400),
    "IBM Plex Sans": ("'IBM Plex Sans', 'Segoe UI', Arial, sans-serif", 400),
}


def _emu_px(value) -> float:
    return Emu(value).inches * PX


def _solid_color(element) -> str | None:
    fill = element.find(qn("a:solidFill"))
    if fill is None:
        return None
    rgb = fill.find(qn("a:srgbClr"))
    return f"#{rgb.get('val')}" if rgb is not None else None


def _run_style(r_pr, default_size: float) -> str:
    size = int(r_pr.get("sz")) / 100 if r_pr is not None and r_pr.get("sz") else default_size
    latin = r_pr.find(qn("a:latin")) if r_pr is not None else None
    family, weight = FONT_STACKS.get(latin.get("typeface") if latin is not None else "IBM Plex Sans", FONT_STACKS["IBM Plex Sans"])
    if r_pr is not None and r_pr.get("b") == "1":
        weight = 700
    color = (_solid_color(r_pr) if r_pr is not None else None) or "#262525"
    return f"font-family:{family};font-weight:{weight};font-size:{size * PX / 72:.1f}px;color:{color}"


def _text_html(shape) -> str:
    body_pr = shape.text_frame._txBody.find(qn("a:bodyPr"))
    anchor = {"t": "flex-start", "ctr": "center", "b": "flex-end"}.get(body_pr.get("anchor", "t"), "flex-start")
    pad = [_emu_px(int(body_pr.get(k, d))) for k, d in (("tIns", 45720), ("rIns", 91440), ("bIns", 45720), ("lIns", 91440))]
    paragraphs = []
    for p in shape.text_frame._txBody.findall(qn("a:p")):
        p_pr = p.find(qn("a:pPr"))
        align = {"ctr": "center", "r": "right", "just": "justify"}.get(p_pr.get("algn") if p_pr is not None else None, "left")
        runs = "".join(
            f'<span style="{_run_style(r.find(qn("a:rPr")), 18)}">{html.escape(r.findtext(qn("a:t")) or "")}</span>'
            for r in p.findall(qn("a:r"))
        )
        paragraphs.append(f'<p style="text-align:{align}">{runs or "&nbsp;"}</p>')
    return (
        f'<div class="text" style="justify-content:{anchor};padding:{pad[0]:.0f}px {pad[1]:.0f}px {pad[2]:.0f}px {pad[3]:.0f}px">'
        + "".join(paragraphs)
        + "</div>"
    )


def slide_html(slide, assets: Path, number: int) -> str:
    bg = slide._element.cSld.bg
    background = (_solid_color(bg.find(qn("p:bgPr"))) if bg is not None and bg.find(qn("p:bgPr")) is not None else None) or "#FFFFFF"
    parts = []
    for i, shape in enumerate(slide.shapes):
        box = f"left:{_emu_px(shape.left):.1f}px;top:{_emu_px(shape.top):.1f}px;width:{_emu_px(shape.width):.1f}px;height:{_emu_px(shape.height):.1f}px"
        geom = shape._element.find(".//" + qn("a:prstGeom"))
        prst = geom.get("prst") if geom is not None else "rect"
        radius = "border-radius:50%;" if prst == "ellipse" else "border-radius:28px;" if prst == "roundRect" else ""
        if shape.shape_type == 13:
            name = assets / f"s{number}_{i}.{shape.image.ext}"
            name.write_bytes(shape.image.blob)
            parts.append(f'<img class="shape" style="{box};{radius}" src="{name.name}">')
            continue
        sp_pr = shape._element.find(qn("p:spPr"))
        fill = _solid_color(sp_pr) if sp_pr is not None else None
        style = box + ";" + radius + (f"background:{fill};" if fill else "")
        inner = _text_html(shape) if shape.has_text_frame and shape.text_frame.text.strip() else ""
        if fill or inner:
            parts.append(f'<div class="shape" style="{style}">{inner}</div>')
    return f'<section class="slide" style="background:{background}">{"".join(parts)}</section>'


def build_pdf(pptx_path: Path, out: Path) -> int:
    assets = BUILD / "presentation_assets"
    assets.mkdir(parents=True, exist_ok=True)
    prs = Presentation(str(pptx_path))
    slides = "".join(slide_html(s, assets, n) for n, s in enumerate(prs.slides, start=1))
    page = f"""<!DOCTYPE html><html lang="ru"><head><meta charset="utf-8"><base href="{assets.resolve().as_uri()}/">
<style>
@page {{ size: 1920px 1080px; margin: 0; }}
* {{ box-sizing: border-box; }}
body {{ margin: 0; }}
.slide {{ position: relative; width: 1920px; height: 1080px; overflow: hidden; page-break-after: always; }}
.shape {{ position: absolute; }}
img.shape {{ object-fit: fill; }}
.text {{ position: absolute; inset: 0; display: flex; flex-direction: column; }}
.text p {{ margin: 0 0 0.32em; line-height: 1.22; }}
</style></head><body>{slides}</body></html>"""
    html_path = BUILD / "presentation.html"
    html_path.write_text(page, encoding="utf-8")
    pages = html_to_pdf(html_path, out)
    print(f"wrote {out} ({pages} pages)")
    return pages


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE)
    args = parser.parse_args()
    pptx_path = DOCS / "presentation.pptx"
    build_pptx(args.template, pptx_path)
    build_pdf(pptx_path, DOCS / "presentation.pdf")


if __name__ == "__main__":
    main()
