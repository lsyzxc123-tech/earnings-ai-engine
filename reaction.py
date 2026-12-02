# -*- coding: utf-8 -*-
"""발표 직후 주가 반응 분석 (API 비용 0)
백필로 채점한 2분기 발표에 '시장의 첫 반응'을 붙여, 미리 정한 두 가설을 판정합니다.
  H1: 발표 직후 반응이 좋았던 종목은 이후 20거래일도 시장보다 잘한다 (기준 수치는 비공개 설정)
  H2: AI(챔피언 v1) 점수와 반응이 같은 방향이면 흐름이 더 강하게 이어진다
      (같은 방향 그룹의 '흐름 지속'이 반대 방향 그룹보다 기준 이상 크고, 같은 방향 그룹 자체도 플러스)
판정 기준은 결과를 보기 전에 정했으며, 바꾸지 않습니다.
"""
import os, json, datetime as dt
import numpy as np
import pandas as pd
from zoneinfo import ZoneInfo

# ===== 미리 정한 규칙 (결과를 본 뒤 바꾸지 않음) =====
RID = "v1"                      # 판정에 쓰는 기준: 챔피언 v1 하나만 (시험 횟수 제한)
HORIZONS = [5, 10, 20]
import corecfg
_K = corecfg.params('reaction')
H1_MIN_RHO = _K["H1_MIN_RHO"]
H2_MIN_GAP = _K["H2_MIN_GAP"]  # %p
BASE, REPORTS = os.environ.get("EAI_DATA_DIR", "data"), os.environ.get("EAI_REPORT_DIR", "reports")
P_BF, P_LOG = f"{BASE}/backfill_scores.csv", f"{BASE}/changelog.md"
ET, KST = ZoneInfo("America/New_York"), ZoneInfo("Asia/Seoul")
now_et = dt.datetime.now(ET); today = dt.datetime.now(KST).strftime("%Y-%m-%d")
os.makedirs(REPORTS, exist_ok=True)

assert os.path.exists(P_BF), "⚠️ data/backfill_scores.csv가 없습니다. 백필을 먼저 실행하세요"
bf = pd.read_csv(P_BF)
d = bf[bf["rid"] == RID].drop_duplicates("accession").copy()
assert len(d), f"⚠️ 기준 {RID}로 채점한 기록이 없습니다"
d["accepted"] = pd.to_datetime(d["accepted_et"])
print(f"📈 발표 직후 반응 분석 | 기준 {RID} | 발표 {len(d)}건")

# ===== 주가 =====
import yfinance as yf
tks = sorted(set(d["ticker"]) | {"SPY"})
raw = yf.download(tks, start=(d["accepted"].min() - pd.Timedelta(days=10)).strftime("%Y-%m-%d"),
                  interval="1d", group_by="ticker", auto_adjust=True, progress=False)
px = {t: raw[t].dropna(how="all") for t in tks if t in raw.columns.get_level_values(0)}
if (now_et.hour, now_et.minute) < (16, 30):
    px = {t: v[v.index.date < now_et.date()] for t, v in px.items()}
spy = px["SPY"]

def reaction_day(t):
    """발표가 처음 반영되는 거래일: 장 마감(16:00) 전 접수면 그날, 이후면 다음 거래일"""
    day = t.normalize()
    if not (t.weekday() < 5 and t.time() < dt.time(16, 0)):
        day += pd.Timedelta(days=1)
    return day

rows = []
for r in d.itertuples():
    p = px.get(r.ticker)
    if p is None or p.empty:
        continue
    R = reaction_day(r.accepted)
    i = p.index.searchsorted(R); j = spy.index.searchsorted(R)
    if i < 1 or j < 1 or i + 1 >= len(p) or j + 1 >= len(spy):
        continue
    if p.index[i] != spy.index[j]:                      # 같은 거래일로 맞추기
        j = spy.index.searchsorted(p.index[i])
        if j < 1 or j >= len(spy) or spy.index[j] != p.index[i]:
            continue
    ear = (p["Close"].iloc[i] / p["Close"].iloc[i - 1] - spy["Close"].iloc[j] / spy["Close"].iloc[j - 1]) * 100
    row = {"accession": r.accession, "ticker": r.ticker, "accepted_et": r.accepted_et, "반응일": p.index[i].date(),
           "score": r.score, "반응%": round(ear, 2)}
    for h in HORIZONS:                                  # 반응 다음 날 시가 진입 → h거래일 뒤 종가
        a, b = i + 1, i + h
        if b < len(p) and j + h < len(spy):
            post = (p["Close"].iloc[b] / p["Open"].iloc[a] - spy["Close"].iloc[j + h] / spy["Open"].iloc[j + 1]) * 100
            row[f"이후{h}%"] = round(post, 2)
        else:
            row[f"이후{h}%"] = np.nan
    rows.append(row)
df = pd.DataFrame(rows)
print(f"   반응 계산 {len(df)}건 (주가 누락 제외)")

# ===== 판정 =====
def spear(a, b):
    m = a.notna() & b.notna()
    return float(a[m].rank().corr(b[m].rank())) if m.sum() >= 10 else np.nan
def tstat(x):
    x = x.dropna()
    return float(x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))) if len(x) >= 5 and x.std(ddof=1) > 0 else np.nan

df["방향일치"] = np.where(df["score"] == 0, "AI 중립",
                     np.where(np.sign(df["score"]) == np.sign(df["반응%"]), "같은 방향", "반대 방향"))
for h in HORIZONS:
    df[f"지속{h}%"] = df[f"이후{h}%"] * np.sign(df["반응%"])   # 플러스면 반응 방향으로 흐름이 이어짐

detail = []
for h in HORIZONS:
    rec = {"보유일": h, "H1 순위상관(반응 vs 이후)": round(spear(df["반응%"], df[f"이후{h}%"]), 3)}
    for g in ["같은 방향", "반대 방향", "AI 중립"]:
        x = df[df["방향일치"] == g][f"지속{h}%"]
        rec[f"{g} 건수"] = int(x.notna().sum()); rec[f"{g} 지속 평균%"] = round(x.mean(), 2) if x.notna().any() else np.nan
        rec[f"{g} t값"] = round(tstat(x), 2) if x.notna().sum() >= 5 else np.nan
    rec["H2 차이%p"] = round(rec["같은 방향 지속 평균%"] - rec["반대 방향 지속 평균%"], 2)
    detail.append(rec)
detail = pd.DataFrame(detail)

# 견고성: 시즌 앞·뒤 절반
mid = df["accepted_et"].sort_values().iloc[len(df) // 2]
halves = []
for name, part in [("앞 절반", df[df["accepted_et"] < mid]), ("뒤 절반", df[df["accepted_et"] >= mid])]:
    same = part[part["방향일치"] == "같은 방향"]["지속20%"]; opp = part[part["방향일치"] == "반대 방향"]["지속20%"]
    halves.append({"구간": name, "건수": len(part), "H1 순위상관(20일)": round(spear(part["반응%"], part["이후20%"]), 3),
                   "같은 방향 지속%": round(same.mean(), 2), "반대 방향 지속%": round(opp.mean(), 2),
                   "H2 차이%p": round(same.mean() - opp.mean(), 2)})
halves = pd.DataFrame(halves)

d20 = detail[detail["보유일"] == 20].iloc[0]
h1_rho = d20["H1 순위상관(반응 vs 이후)"]
h1_pass = bool(pd.notna(h1_rho) and h1_rho >= H1_MIN_RHO and (halves["H1 순위상관(20일)"] > 0).all())
h2_gap, h2_same = d20["H2 차이%p"], d20["같은 방향 지속 평균%"]
h2_pass = bool(pd.notna(h2_gap) and h2_gap >= H2_MIN_GAP and h2_same > 0 and (halves["H2 차이%p"] > 0).all())

# 참고: 단순 전략 비교 (판정에 쓰지 않음)
def strat(name, sel):
    x = df[sel]["이후20%"].dropna()
    return {"전략(참고)": name, "건수": len(x), "20일 평균 초과%": round(x.mean(), 2) if len(x) else np.nan,
            "승률%": round((x > 0).mean() * 100, 1) if len(x) else np.nan}
strats = pd.DataFrame([strat("전체", df["반응%"].notna()),
                       strat("반응 좋음(>0) 모두 매수", df["반응%"] > 0),
                       strat("AI +1 이상 모두 매수", df["score"] >= 1),
                       strat("반응 좋음 + AI +1 이상", (df["반응%"] > 0) & (df["score"] >= 1)),
                       strat("반응 좋음 + AI −1 이하", (df["반응%"] > 0) & (df["score"] <= -1))])

verdict = pd.DataFrame([
    {"가설": "H1 반응 방향으로 흐름이 이어진다", "기준": f"20일 순위상관 ≥ {H1_MIN_RHO}, 앞·뒤 절반 모두 플러스",
     "결과": f"순위상관 {h1_rho:.3f} | 앞 {halves.iloc[0]['H1 순위상관(20일)']:.3f} / 뒤 {halves.iloc[1]['H1 순위상관(20일)']:.3f}",
     "판정": "✅ 통과" if h1_pass else "❌ 불합격"},
    {"가설": "H2 AI와 반응이 같은 방향이면 더 강하게 이어진다", "기준": f"20일 지속 차이 ≥ {H2_MIN_GAP}%p, 같은 방향 > 0, 앞·뒤 절반 모두 플러스",
     "결과": f"같은 방향 {h2_same:+.2f}% vs 반대 방향 {d20['반대 방향 지속 평균%']:+.2f}% (차이 {h2_gap:+.2f}%p) | 앞 {halves.iloc[0]['H2 차이%p']:+.2f} / 뒤 {halves.iloc[1]['H2 차이%p']:+.2f}",
     "판정": "✅ 통과" if h2_pass else "❌ 불합격"}])
print("\n🏁 판정"); print(verdict.to_string(index=False))
print("\n📊 보유기간별"); print(detail.to_string(index=False))
print("\n🔁 견고성 (시즌 앞·뒤 절반)"); print(halves.to_string(index=False))
print("\n💡 참고 전략 (판정에 쓰지 않음)"); print(strats.to_string(index=False))

# ===== 그래프 =====
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(14, 5))
ax[0].scatter(df["반응%"].clip(-25, 25), df["이후20%"].clip(-30, 30), s=10, alpha=0.5)
ax[0].axhline(0, color="black", lw=0.8); ax[0].axvline(0, color="black", lw=0.8)
ax[0].set_xlabel("Announcement reaction vs SPY (%)"); ax[0].set_ylabel("Next 20-day excess return (%)")
ax[0].set_title(f"H1: rank corr {h1_rho:.3f}"); ax[0].grid(alpha=0.3)
g = detail.set_index("보유일")[["같은 방향 지속 평균%", "반대 방향 지속 평균%", "AI 중립 지속 평균%"]]
g.columns = ["AI agrees", "AI disagrees", "AI neutral"]
g.plot(kind="bar", ax=ax[1], rot=0, color=["#2ca02c", "#d62728", "#999999"])
ax[1].axhline(0, color="black", lw=0.8); ax[1].set_xlabel("Holding days after reaction")
ax[1].set_ylabel("Continuation in reaction direction (%)"); ax[1].set_title("H2: continuation by AI agreement"); ax[1].grid(alpha=0.3, axis="y")
fig.tight_layout(); png = f"{BASE}/reaction.png"; fig.savefig(png, dpi=100); plt.close(fig)

# ===== 저장 =====
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.drawing.image import Image as XLImage
xlsx = f"{REPORTS}/reaction_{today}.xlsx"
with pd.ExcelWriter(xlsx, engine="openpyxl") as xw:
    verdict.to_excel(xw, sheet_name="판정", index=False)
    detail.to_excel(xw, sheet_name="보유기간별", index=False)
    halves.to_excel(xw, sheet_name="견고성", index=False)
    strats.to_excel(xw, sheet_name="참고 전략", index=False)
    df.sort_values("accepted_et").to_excel(xw, sheet_name="발표별 데이터", index=False)
    for ws in xw.book.worksheets:
        for c in ws[1]:
            c.font = Font(bold=True, color="FFFFFF"); c.fill = PatternFill("solid", fgColor="1F3864")
        for col in ws.columns:
            ws.column_dimensions[get_column_letter(col[0].column)].width = max(8, min(60, max(len(str(c.value or "")) for c in col) + 2))
        ws.freeze_panes = "A2"
    img = XLImage(png); img.width, img.height = img.width * 0.75, img.height * 0.75
    xw.book["판정"].add_image(img, "A6")
with open(P_LOG, "a", encoding="utf-8") as fh:
    fh.write(f"## 📈 발표 직후 반응 분석 ({today}, 2분기 백필 {len(df)}건, 기준 {RID})\n"
             f"- H1 {verdict.iloc[0]['판정']}: {verdict.iloc[0]['결과']}\n"
             f"- H2 {verdict.iloc[1]['판정']}: {verdict.iloc[1]['결과']}\n"
             "- 예선 결과이며, 통과한 가설만 3분기 실시간 데이터로 재검증합니다.\n\n")
print(f"\n📊 리포트 저장: {xlsx}")
