"""Free email through Gmail SMTP using an app password stored in GitHub Secrets."""
from __future__ import annotations

import html
import logging
import os
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

log = logging.getLogger("cryptobot.notify")


def _money(v):
    if v is None:
        return "—"
    return f"${v:,.0f}" if v >= 100 else f"${v:,.4f}"


def _usd(v):
    return f"${v / 1e9:.2f}B" if v >= 1e9 else f"${v / 1e6:.1f}M" if v >= 1e6 else f"${v / 1e3:.0f}K"


def _zone(z):
    if abs(z["high"] / z["low"] - 1) < 0.0005:
        return _money(z["mid"])
    return f"{_money(z['low'])}–{_money(z['high'])}"


def subject(fc: dict) -> str:
    parts = [f"{c} {d['call']} {d['prob_call'] * 100:.1f}%" for c, d in fc["coins"].items() if d.get("call")]
    return f"CryptoBot {fc['run_time_manila_short']} — " + " · ".join(parts)


def body_html(fc: dict) -> str:
    e = html.escape
    out = [f"<div style='font-family:Arial,sans-serif;max-width:560px'>",
           f"<h2 style='margin:0 0 4px'>CryptoBot forecast</h2>",
           f"<div style='color:#666;margin-bottom:12px'>Made {e(fc['run_time_manila'])} · for {e(fc['target_time_manila'])} (Manila time)</div>"]
    if not fc.get("model_validated", True):
        out.append("<div style='background:#fff4e5;padding:8px;border-radius:6px;margin-bottom:12px'>"
                   "Model has not yet beaten the baselines in testing. Treat these calls as unproven.</div>")
    for coin, d in fc["coins"].items():
        if not d.get("call"):
            out.append(f"<h3>{coin}: skipped</h3><p>{e('; '.join(d.get('data_notes', [])))}</p>")
            continue
        color = "#0a7d38" if d["call"] == "UP" else "#c0392b"
        out.append("<div style='border:1px solid #ddd;border-radius:8px;padding:12px;margin-bottom:12px'>")
        out.append(f"<div style='font-size:18px'><b>{coin}</b> &nbsp; <b style='color:{color}'>{d['call']} {d['prob_call'] * 100:.1f}%</b>"
                   f" <span style='color:#666'>({d['strength']})</span></div>")
        out.append(f"<div style='color:#666'>Now {_money(d['price'])}</div><ol style='padding-left:18px'>")
        out += [f"<li>{e(r)}</li>" for r in d["reasons"]]
        out.append("</ol>")
        for i, r in enumerate(d.get("resistances") or [], 1):
            out.append(f"<div>Resistance {i}: {_zone(r)} ({r['dist_pct']:+.1f}%, {e(', '.join(r['sources']))})</div>")
        for i, s_ in enumerate(d.get("supports") or [], 1):
            out.append(f"<div>Support {i}: {_zone(s_)} ({s_['dist_pct']:+.1f}%, {e(', '.join(s_['sources']))})</div>")
        lq = d.get("liquidity") or {}
        for name, key in (("Liquidity above", "upper"), ("Liquidity below", "lower")):
            z = lq.get(key)
            if z:
                out.append(f"<div style='color:#a16207'>{name}: {_zone(z)} ({z['dist_pct']:+.1f}%, {e(', '.join(z['sources']))})</div>")
        ma = d.get("moving_averages") or {}
        for n in (50, 100):
            if f"ma{n}" in ma:
                out.append(f"<div>{n}-day MA: {_money(ma[f'ma{n}'])} — price {abs(ma[f'ma{n}_dist_pct']):.1f}% "
                           f"{'above' if ma[f'ma{n}_dist_pct'] > 0 else 'below'} (target {ma[f'ma{n}_move_pct']:+.1f}%)</div>")
        ind = []
        if d.get("rsi_1h") is not None:
            ind.append(f"RSI 1h {d['rsi_1h']:.0f}")
        if d.get("rsi_4h") is not None:
            ind.append(f"RSI 4h {d['rsi_4h']:.0f}")
        if d.get("mvrv"):
            ind.append(f"MVRV {d['mvrv']:.2f} ({e(d.get('mvrv_zone') or '')})")
        if ind:
            out.append(f"<div>{' · '.join(ind)}</div>")
        v = d.get("volume") or {}
        if v:
            out.append(f"<div>Volume 24h {_usd(v['last_24h_usd'])} ({v['vs_7d_avg_day'] * 100:+.0f}% vs 7-day avg) · "
                       f"7-day high {_usd(v['high_24h_usd'])} · low {_usd(v['low_24h_usd'])}</div>")
        for rk in d.get("risks", []):
            out.append(f"<div style='color:#b35c00'>Risk: {e(rk)}</div>")
        pv = d.get("previous")
        if pv:
            mark = "✓" if pv["correct"] else "✗"
            out.append(f"<div style='margin-top:6px;color:#666'>Last call: {pv['call']} {pv['prob_call'] * 100:.1f}% → "
                       f"{pv['actual']} {pv['move_pct']:+.2f}% {mark}</div>")
        sc = d.get("scorecard", {})
        if sc.get("n"):
            out.append(f"<div style='color:#666'>Hit rate 30 days: {sc['hit_30d'] * 100:.0f}% of {sc['n_30d']} · "
                       f"all time: {sc['hit'] * 100:.0f}% of {sc['n']}</div>")
        out.append("</div>")
    if fc.get("page_url"):
        out.append(f"<p><a href='{e(fc['page_url'])}'>Open the CryptoBot page</a></p>")
    out.append("<p style='color:#999;font-size:12px'>Research tool, not financial advice.</p></div>")
    return "".join(out)


def send(fc: dict) -> bool:
    user = os.environ.get("GMAIL_USER")
    pw = os.environ.get("GMAIL_APP_PASSWORD")
    to = os.environ.get("EMAIL_TO") or user
    if not (user and pw and to):
        log.warning("email secrets not set; skipping email")
        return False
    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject(fc)
    msg["From"] = f"CryptoBot <{user}>"
    msg["To"] = to
    msg.attach(MIMEText(body_html(fc), "html", "utf-8"))
    try:
        with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=30) as s:
            s.login(user, pw)
            s.sendmail(user, [to], msg.as_string())
        return True
    except Exception as e:  # noqa: BLE001
        log.error("email failed: %s", e)
        return False
