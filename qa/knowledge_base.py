from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class KBEntry:
    title: str
    answer: str
    keywords: tuple[str, ...]
    sources: tuple[str, ...]


KB: tuple[KBEntry, ...] = (
    KBEntry(
        title="Beta分布を使う理由",
        answer=(
            "今回の観測は x∈[0,1] の連続値なので、離散カテゴリ分布ではなく"
            "連続分布である Beta 分布を使うのが自然です。"
        ),
        keywords=("beta", "連続", "[0,1]", "なぜ", "理由"),
        sources=("docs/tutorial.md", "docs/continuous_prediction_design.md"),
    ),
    KBEntry(
        title="区間幅が縮む理由",
        answer=(
            "観測が増えるほど平均推定の不確実性が下がるため、"
            "信用区間の幅は通常縮小します。"
        ),
        keywords=("区間", "幅", "縮小", "収束", "信用区間"),
        sources=("docs/tutorial.md", "src/continuous_blackbox/analysis.py"),
    ),
    KBEntry(
        title="Moment推定とMCMCの違い",
        answer=(
            "Moment推定は高速で軽量、MCMCは計算コストが高い代わりに"
            "事後分布をより直接的に近似できます。"
        ),
        keywords=("mcmc", "moment", "比較", "違い", "推論法"),
        sources=("docs/advanced_continuous_topics.md", "inference_comparison_demo.py"),
    ),
)


def score_entry(query: str, entry: KBEntry) -> int:
    q = query.lower()
    return sum(1 for kw in entry.keywords if kw in q)


def lookup(query: str, top_k: int = 3) -> list[KBEntry]:
    scored = [(score_entry(query, e), e) for e in KB]
    scored.sort(key=lambda x: x[0], reverse=True)
    return [e for s, e in scored if s > 0][:top_k]


def list_all_sources(entries: Iterable[KBEntry]) -> list[str]:
    unique: list[str] = []
    for e in entries:
        for src in e.sources:
            if src not in unique:
                unique.append(src)
    return unique
