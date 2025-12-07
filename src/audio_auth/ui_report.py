"""
HTML rendering of verification results inside a notebook (IPython).
"""

from __future__ import annotations

from typing import List, Dict, Any

from IPython.display import display, HTML
from urllib.parse import urlparse


def calculate_metrics(
    verification_data: List[List[Dict[str, Any]]]
) -> tuple[float, str, str]:
    """
    Aggregate evidence scores to a single score + label + color.

    Returns:
        (final_score, verdict_label, hex_color)
    """
    total_score = 0.0
    item_count = 0

    for group in verification_data:
        for item in group:
            if "score" in item:
                total_score += float(item["score"])
                item_count += 1

    if item_count == 0:
        return 0.0, "Insufficient Data", "#95a5a6"

    final_score = total_score / item_count

    if final_score >= 0.8:
        return final_score, "HIGHLY CREDIBLE", "#27ae60"
    if final_score >= 0.6:
        return final_score, "CREDIBLE", "#2ecc71"
    if final_score >= 0.4:
        return final_score, "UNCERTAIN", "#f39c12"
    return final_score, "LOW CREDIBILITY", "#c0392b"


def render_report(transcript: str, verification_data: List[List[Dict[str, Any]]]) -> None:
    """
    Render an HTML credibility report for the transcript + verification data.
    Intended for notebook usage.
    """
    comp_score, comp_verdict, comp_color = calculate_metrics(verification_data)
    comp_percent = int(comp_score * 100)

    css = """
    <style>
        .report-container { font-family: 'Helvetica Neue', Helvetica, Arial, sans-serif; max-width: 800px; margin: 0 auto; border: 1px solid #e0e0e0; border-radius: 12px; overflow: hidden; box-shadow: 0 4px 12px rgba(0,0,0,0.05); }

        .score-hero { background: linear-gradient(135deg, #2c3e50 0%, #34495e 100%); color: white; padding: 30px; display: flex; align-items: center; justify-content: space-between; }
        .hero-left { flex: 1; }
        .hero-title { font-size: 14px; text-transform: uppercase; letter-spacing: 1px; opacity: 0.8; margin-bottom: 5px; }
        .hero-verdict { font-size: 32px; font-weight: 800; letter-spacing: -0.5px; }

        .hero-right { text-align: right; }
        .score-circle { width: 80px; height: 80px; border-radius: 50%; border: 6px solid rgba(255,255,255,0.2); display: flex; align-items: center; justify-content: center; font-size: 24px; font-weight: bold; position: relative; }

        .section-box { padding: 25px; border-bottom: 1px solid #eee; background: white; }
        .section-label { font-size: 12px; font-weight: 700; color: #7f8c8d; text-transform: uppercase; margin-bottom: 12px; }
        .transcript-box { background: #f8f9fa; padding: 15px; border-left: 4px solid #3498db; border-radius: 4px; color: #555; font-style: italic; line-height: 1.5; }

        .evidence-group { margin-bottom: 20px; }
        .group-header { display: flex; align-items: center; margin-bottom: 10px; font-size: 14px; font-weight: 600; color: #2c3e50; }
        .status-dot { height: 10px; width: 10px; border-radius: 50%; display: inline-block; margin-right: 8px; }

        .evidence-item { border: 1px solid #eee; border-radius: 8px; padding: 12px; margin-bottom: 8px; background: white; transition: transform 0.1s; }
        .evidence-item:hover { background: #fafafa; border-color: #ddd; }
        .item-top { display: flex; justify-content: space-between; margin-bottom: 6px; }
        .source-link { color: #2980b9; text-decoration: none; font-weight: 600; font-size: 14px; }
        .confidence-pill { background: #eee; padding: 2px 8px; border-radius: 10px; font-size: 11px; font-weight: bold; color: #555; }
        .item-desc { font-size: 13px; color: #666; line-height: 1.4; }

        .empty-msg { color: #999; font-style: italic; font-size: 13px; padding: 10px; text-align: center; border: 1px dashed #eee; border-radius: 6px; }
    </style>
    """

    html = f"""
    {css}
    <div class="report-container">

        <div class="score-hero">
            <div class="hero-left">
                <div class="hero-title">Aggregate Verification Score</div>
                <div class="hero-verdict" style="color: {comp_color}; text-shadow: 0 2px 4px rgba(0,0,0,0.3);">{comp_verdict}</div>
                <div style="font-size: 12px; opacity: 0.7; margin-top: 5px;">Based on {sum(len(x) for x in verification_data)} evidence points</div>
            </div>
            <div class="hero-right">
                <div class="score-circle" style="border-color: {comp_color}; color: white;">
                    {comp_percent}%
                </div>
            </div>
        </div>

        <div class="section-box">
            <div class="section-label">Source Transcript</div>
            <div class="transcript-box">"{transcript}"</div>
        </div>

        <div class="section-box" style="background: #fdfdfd;">
            <div class="section-label">Evidence Breakdown</div>
    """

    for i, group in enumerate(verification_data):
        if not group:
            dot_color = "#ccc"
            status_txt = "Skipped / Private"
        else:
            avg = sum(float(x.get("score", 0.0)) for x in group) / len(group)
            if avg > 0.7:
                dot_color = "#27ae60"
            elif avg > 0.4:
                dot_color = "#f39c12"
            else:
                dot_color = "#c0392b"
            status_txt = f"Confidence: {int(avg * 100)}%"

        html += f"""
        <div class="evidence-group">
            <div class="group-header">
                <span class="status-dot" style="background: {dot_color};"></span>
                <span>Segment #{i+1} <span style="font-weight:400; color:#999; font-size:12px; margin-left:5px;">({status_txt})</span></span>
            </div>
        """

        if not group:
            html += '<div class="empty-msg">No public evidence found or content marked irrelevant.</div>'
        else:
            for item in group:
                score = float(item.get("score", 0.0))
                if score > 0.7:
                    pill_bg, pill_color = "#d4edda", "#155724"
                elif score > 0.4:
                    pill_bg, pill_color = "#fff3cd", "#856404"
                else:
                    pill_bg, pill_color = "#f8d7da", "#721c24"

                domain = urlparse(item.get("url", "")).netloc.replace("www.", "")

                html += f"""
                <div class="evidence-item">
                    <div class="item-top">
                        <a href="{item.get('url')}" target="_blank" class="source-link">🔗 {domain or "Unknown source"}</a>
                        <span class="confidence-pill" style="background:{pill_bg}; color:{pill_color};">
                            {int(score*100)}% Trust
                        </span>
                    </div>
                    <div class="item-desc">{item.get('explain', 'No explanation provided.')}</div>
                </div>
                """

        html += "</div>"

    html += """
        </div>
    </div>
    """

    display(HTML(html))
