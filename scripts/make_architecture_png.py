"""Render the solution architecture diagram to docs/architecture.png."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "architecture.png"

LANES = [
    (0.2, "1. Источники данных", "#FFF4E5"),
    (3.5, "2. Обработка", "#E8F1F8"),
    (7.0, "3. Хранилища", "#EAF7EE"),
    (10.5, "4. ML: обучение и оценка", "#F3EEFB"),
    (14.0, "5. API и мониторинг", "#FDECEC"),
]
LANE_W = 3.2


def box(ax, x, y, w, h, title, body="", fc="white", ec="#1F3A5F"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", lw=1.3, ec=ec, fc=fc))
    ax.text(x + w / 2, y + h - 0.17, title, ha="center", va="top", fontsize=8.6, weight="bold", color="#102A43")
    if body:
        ax.text(x + w / 2, y + h - 0.47, body, ha="center", va="top", fontsize=7.2, color="#243B53", linespacing=1.25)


def arrow(ax, start, end, label="", color="#334E68", style="-|>", rad=0.0, ls="-"):
    ax.add_patch(
        FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=11, lw=1.2, color=color, ls=ls,
                        connectionstyle=f"arc3,rad={rad}")
    )
    if label:
        mx, my = (start[0] + end[0]) / 2, (start[1] + end[1]) / 2
        ax.text(mx, my + 0.1, label, ha="center", va="bottom", fontsize=6.6, color=color, style="italic",
                bbox=dict(fc="white", ec="none", pad=0.4, alpha=0.85))


def route(ax, points, label="", label_at=0, color="#334E68", rotation=0):
    """Orthogonal polyline with an arrow head on the last segment."""
    xs, ys = zip(*points[:-1])
    ax.plot(xs, ys, color=color, lw=1.2)
    arrow(ax, points[-2], points[-1], color=color)
    if label:
        (x1, y1), (x2, y2) = points[label_at], points[label_at + 1]
        ax.text((x1 + x2) / 2, (y1 + y2) / 2, label, ha="center", va="center", fontsize=6.6, color=color,
                style="italic", rotation=rotation, bbox=dict(fc="white", ec="none", pad=0.4, alpha=0.9))


def main() -> None:
    fig, ax = plt.subplots(figsize=(18, 10))
    ax.set_xlim(0, 17.5)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("Предиктивное обслуживание коммутаторов D-Link DES / TP-Link T: архитектура решения", fontsize=15, weight="bold", pad=10)

    for x, title, color in LANES:
        ax.add_patch(FancyBboxPatch((x, 1.2), LANE_W, 8.3, boxstyle="round,pad=0.02,rounding_size=0.1", lw=0, fc=color))
        ax.text(x + LANE_W / 2, 9.3, title, ha="center", va="center", fontsize=10, weight="bold", color="#334E68")

    # 1. Sources
    box(ax, 0.4, 7.2, 2.8, 1.7, "Парк коммутаторов", "NetBox: инвентарь 588 устр.\nполлер SNMP/syslog: сутки\nservice desk: заявки\n(синтетический генератор)")
    box(ax, 0.4, 5.2, 2.8, 1.5, "Веб-источники", "dlink.ru, tp-link.com: T_max,\nMTBF, вентилятор (scraping)\nOpen-Meteo: жара, грозы")
    box(ax, 0.4, 2.9, 2.8, 1.8, "Поток телеметрии", "январь 2026 (OPS) из RAW\n→ JSON-сообщения\nschema_version=2\n+ битые сообщения (тест DLQ)")

    # 2. Processing
    box(ax, 3.7, 6.6, 2.8, 2.3, "ETL pipeline", "md5 → load_batches\nочистка (13 шагов, журнал)\nкачество (5 измерений)\nFE: окна 7/30 сут, тренды,\n4 индекса здоровья, аномалии")
    box(ax, 3.7, 4.3, 2.8, 1.8, "Kafka producer", "ключ = SW-xxxx\nпартиция = crc32 % 3\nacks=all, idempotence, lz4\nretry + журнал отказов")
    box(ax, 3.7, 1.5, 2.8, 2.3, "Kafka (KRaft)", "switch.telemetry ×3 партиции\nswitch.telemetry.dlq\nnoc.alerts\n\nconsumer group ×N:\ncommit после PG + Redis", fc="#F7FBFF")

    # 3. Storage
    box(ax, 7.2, 4.4, 2.8, 4.5, "PostgreSQL", "raw — immutable (триггеры)\nинвентарь, телеметрия, заявки\ncleaned — + cleaning_log,\nquality_report\nfeatures — метка, окна\nenriched — даташиты, погода,\nиндексы здоровья, аномалии\nfeature_store — реестр,\nустройство × дата, backfill\nmart — matview состояния\nпарка, AFR, опережение")
    box(ax, 7.2, 1.5, 2.8, 2.4, "Redis (online FS)", "pdm:features:{id} — вектор\n41 признака\npdm:history:{id} — 36 суток\npdm:device / pdm:weather\npdm:stream:stats, alert:last")

    # 4. ML
    box(ax, 10.7, 6.6, 2.8, 2.3, "Обучение", "split по device_id 80/20\nGroupKFold(5), RandomizedSearch\nLR · RF · LightGBM · MLP\nпорог по OOF: Recall/FPR,\nзатем min cost FN:FP = 10:1")
    box(ax, 10.7, 4.2, 2.8, 1.9, "Оценка", "H1–H4: bootstrap, McNemar,\nMann-Whitney; A/B против\nправила аномалий; январь\n2026 out-of-time; latency")
    box(ax, 10.7, 1.5, 2.8, 2.2, "Артефакты модели", "final_model.joblib (+ порог)\nbaseline_model.joblib\ntraining_profile.json (PSI)\nreference_stats.json\nrequirements-model.txt")

    # 5. Serving & monitoring
    box(ax, 14.2, 5.6, 2.8, 3.3, "FastAPI", "POST /predict (entity | вектор)\nPOST /predict/reading\nPOST /predict/batch\nGET /fleet/top-risk\nGET /features/{entity_id}\nPydantic: диапазоны,\nextra=forbid, no NaN")
    box(ax, 14.2, 1.5, 2.8, 3.6, "Мониторинг", "/monitoring/metrics:\nlatency p50/p95/p99,\nalert rate, ошибки, поток\n/monitoring/drift: PSI\nпо окну 1000 запросов\nmart: AFR, опережение\nalerts → NOC (подсистема)")

    # arrows: sources -> processing
    arrow(ax, (3.2, 8.0), (3.7, 7.9), "файлы")
    arrow(ax, (3.2, 5.95), (3.7, 6.9), "HTML/API")
    arrow(ax, (3.2, 3.8), (3.7, 4.9))
    # processing -> storage
    arrow(ax, (6.5, 7.6), (7.2, 7.6), "слои")
    arrow(ax, (6.5, 5.0), (6.5, 3.6), rad=0.0)
    arrow(ax, (6.5, 2.6), (7.2, 2.6), "consumer")
    arrow(ax, (6.5, 2.2), (7.2, 5.0), "upsert stream", rad=-0.25)
    arrow(ax, (7.2, 6.0), (6.5, 4.9), "readings", color="#7B8794", ls="--", rad=0.2)
    # storage internal
    arrow(ax, (8.6, 4.4), (8.6, 3.9), "materialize")
    # storage -> ML
    arrow(ax, (10.0, 7.6), (10.7, 7.6), "training set")
    arrow(ax, (12.1, 6.6), (12.1, 6.1))
    arrow(ax, (12.1, 4.2), (12.1, 3.7))
    # ML -> serving
    route(ax, [(13.5, 2.6), (13.95, 2.6), (13.95, 7.4), (14.2, 7.4)], "load + проверка", label_at=1, rotation=90)
    route(ax, [(10.0, 3.82), (13.7, 3.82), (13.7, 6.3), (14.2, 6.3)], "онлайн-признаки", label_at=0)
    arrow(ax, (15.6, 5.6), (15.6, 5.1), "метрики")
    arrow(ax, (3.7, 2.0), (3.2, 2.0), color="#C53030")
    ax.text(1.8, 2.0, "alerts → NOC, выезд", ha="center", va="center", fontsize=7.2, color="#C53030", weight="bold")

    ax.add_patch(FancyBboxPatch((0.2, 0.15), 17.0, 0.75, boxstyle="round,pad=0.02,rounding_size=0.08", lw=1.2, ec="#486581", fc="#F0F4F8"))
    ax.text(8.7, 0.52, "Docker Compose: postgres · redis · kafka · api (healthcheck) | profile pipeline: etl · trainer · materialize | "
            "profile streaming: producer · consumer (--scale consumer=N)   ·   образ python:3.13-slim, non-root",
            ha="center", va="center", fontsize=8.5, color="#102A43")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
