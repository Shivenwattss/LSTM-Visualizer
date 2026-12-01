import html
import streamlit as st
import numpy as np
import plotly.graph_objects as go
import streamlit.components.v1 as components

st.set_page_config(page_title="LSTM Interactive Lab", page_icon="🧠", layout="wide")

# ---------- Math helpers ----------
def sigmoid(x):
    x = np.clip(x, -60, 60)
    return 1.0 / (1.0 + np.exp(-x))

def fmt(x):
    return f"{float(x):.3f}"

def gate_status(v):
    if v < 0.1:
        return "Nearly closed · very little passes"
    if v > 0.9:
        return "Nearly open · most information passes"
    return "Partly open · some information passes"

# ---------- Consistent dark visual system ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
:root { color-scheme: dark; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
.stApp { background:#0b1020; color:#e8eefb; }
header[data-testid="stHeader"] { background:rgba(11,16,32,.94); }
.block-container { max-width:1600px; padding-top:1.2rem; padding-bottom:3rem; }
h1,h2,h3,h4 { font-family:'Space Grotesk',sans-serif !important; color:#f8fafc !important; }
p,li,label,.stMarkdown,[data-testid="stCaptionContainer"],[data-testid="stWidgetLabel"] { color:#dbe5f5; }
[data-testid="stSidebar"] { background:#111a2e; border-right:1px solid #263752; }
[data-testid="stSidebar"] * { color:#e5edf9; }
[data-testid="stMetric"] { background:#15223a; border:1px solid #304563; border-radius:15px; padding:14px 16px; }
[data-testid="stMetricLabel"] { color:#b9c9e2 !important; }
[data-testid="stMetricValue"] { color:#ffffff !important; }
[data-testid="stMetricDelta"] { color:#8fe0c4 !important; }
.stProgress > div > div { background:#26354c; }
.stProgress [data-testid="stProgressBar"] { background:#36b9a5; }
.stSlider [data-testid="stThumbValue"] { color:#fff; }
.stTextInput input,.stNumberInput input { background:#17243a; color:#fff; border:1px solid #405574; }
div[data-baseweb="select"] > div { background:#17243a; color:#fff; border-color:#405574; }
.hero { padding:1.45rem 1.7rem; border:1px solid #29456d; border-radius:20px; color:#fff;
background:linear-gradient(115deg,#111d38,#183c66 60%,#075b61); margin-bottom:1.2rem; }
.hero h1 { font-size:2.25rem; margin:0; color:#fff !important; }
.hero p { margin:.45rem 0 0; color:#d8e8ff; }
.panel { background:#121e33; border:1px solid #2b405e; border-radius:15px; padding:15px 17px; margin:8px 0; }
.kicker { color:#8eb7ff; font-size:.76rem; font-weight:700; letter-spacing:.1em; text-transform:uppercase; }
.formula { background:#101a2d; border:1px solid #304563; border-left:4px solid #4c9fff; border-radius:12px; padding:12px 16px; margin:8px 0; }
.small-note { color:#aebed6; font-size:.9rem; }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <div class="kicker">INTERACTIVE DEEP LEARNING · LSTM CELL</div>
  <h1>🧠 LSTM Interactive Lab</h1>
  <p>Follow information from the inputs, through all four gate pathways, into cell memory and out as the hidden state.</p>
  <div style="margin-top:.8rem;color:#b9c9e2;font-size:.9rem;">Created by <b style="color:#ffffff;">Shiven Watts</b> &nbsp;·&nbsp; Under the guidance of <b style="color:#ffffff;">Dr. Abhinay Kumar</b></div>
</div>
""", unsafe_allow_html=True)

# ---------- Controls ----------
with st.sidebar:
    st.header("🎛️ LSTM controls")
    st.caption("These controls expose the pre-activation values directly so you can isolate what each gate does.")
    zf = st.slider("Forget gate logit · zᶠ", -8.0, 8.0, 1.4, 0.1)
    zi = st.slider("Input gate logit · zⁱ", -8.0, 8.0, 0.8, 0.1)
    zg = st.slider("Candidate logit · zᵍ", -5.0, 5.0, 0.7, 0.1)
    zo = st.slider("Output gate logit · zᵒ", -8.0, 8.0, 1.0, 0.1)
    st.divider()
    st.caption("Previous states and current input")
    prev_c = st.slider("Previous cell state · Cₜ₋₁", -5.0, 5.0, 2.0, 0.1)
    prev_h = st.slider("Previous hidden state · hₜ₋₁", -1.0, 1.0, 0.35, 0.05)
    x_t = st.slider("Current input · xₜ", -3.0, 3.0, 0.8, 0.1)
    st.divider()
    st.caption("Try a gate logit of −8, 0 and +8. Watch the corresponding pathway close, half-open and open.")

# This is an educational single-cell view: gate logits are directly adjustable.
f = float(sigmoid(zf))
i = float(sigmoid(zi))
g = float(np.tanh(zg))
o = float(sigmoid(zo))
kept = f * prev_c
written = i * g
new_c = kept + written
tanh_c = float(np.tanh(new_c))
new_h = o * tanh_c

# ---------- Gate overview ----------
st.markdown("## 1 · Gate controls: how open is each pathway?")
st.write("Each sigmoid gate converts its logit into a value from 0 to 1. The candidate-memory pathway uses tanh, so its value can be negative or positive.")
cols = st.columns(4)
gate_data = [
    ("FORGET GATE", f, zf, "#fb7185", "σ(zᶠ)"),
    ("INPUT GATE", i, zi, "#60a5fa", "σ(zⁱ)"),
    ("CANDIDATE", g, zg, "#c4b5fd", "tanh(zᵍ)"),
    ("OUTPUT GATE", o, zo, "#e879f9", "σ(zᵒ)"),
]
for col, (name, value, z, color, formula) in zip(cols, gate_data):
    with col:
        st.markdown(f'<div class="panel" style="border-top:4px solid {color};"><div class="kicker">{name}</div><div style="font-size:2rem;font-weight:700;color:#fff;margin:.25rem 0">{value:.3f}</div><div style="color:#b9c9e2">{formula} · input {z:.2f}</div></div>', unsafe_allow_html=True)
        st.progress(float(np.clip(value if name == "CANDIDATE" else value, 0, 1)))
        st.caption(gate_status(value) if name != "CANDIDATE" else "Candidate content · tanh range −1 to +1")

# ---------- Interactive activation graph ----------
st.markdown("## 2 · Interactive activation graph")
graph_choice = st.selectbox("Choose a pathway to inspect", ["All sigmoid gates", "Forget gate", "Input gate", "Output gate", "Candidate tanh"])
xx = np.linspace(-8, 8, 500)
fig = go.Figure()
if graph_choice == "Candidate tanh":
    yy = np.tanh(xx)
    fig.add_trace(go.Scatter(x=xx, y=yy, mode="lines", name="tanh curve", line=dict(color="#c4b5fd", width=4), hovertemplate="Input z = %{x:.2f}<br>tanh(z) = %{y:.4f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[zg], y=[g], mode="markers+text", text=[f"Current ({zg:.1f}, {g:.2f})"], textposition="top center", marker=dict(size=15,color="#c4b5fd",line=dict(color="#fff",width=2)),name="Current candidate"))
    fig.update_yaxes(range=[-1.15,1.15],title="Candidate value")
else:
    fig.add_trace(go.Scatter(x=xx, y=sigmoid(xx), mode="lines", name="sigmoid curve", line=dict(color="#38bdf8", width=4), hovertemplate="Logit z = %{x:.2f}<br>sigmoid(z) = %{y:.4f}<extra></extra>"))
    selected = gate_data[:3:2] if graph_choice == "All sigmoid gates" else [next(d for d in gate_data if d[0].title() == graph_choice.title())]
    if graph_choice == "All sigmoid gates": selected = [gate_data[0],gate_data[1],gate_data[3]]
    for name,value,z,color,formula in selected:
        fig.add_trace(go.Scatter(x=[z],y=[value],mode="markers+text",text=[name.title()],textposition="top center",marker=dict(size=15,color=color,line=dict(color="#fff",width=2)),name=f"{name.title()} · {value:.3f}",hovertemplate=f"{name}<br>z = %{{x:.2f}}<br>gate = %{{y:.4f}}<extra></extra>"))
    fig.add_hline(y=.5,line_dash="dot",line_color="#64748b",annotation_text="0.5 = half open",annotation_font_color="#cbd5e1")
    fig.update_yaxes(range=[-.05,1.12],title="Gate value")
fig.update_layout(template="plotly_dark",height=410,margin=dict(l=20,r=20,t=35,b=35),paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="#101a2d",font=dict(color="#e5edf9",family="DM Sans"),xaxis_title="Pre-activation / logit (z)",hovermode="closest",legend=dict(orientation="h",y=-.2),uirevision="lstm-activation")
st.plotly_chart(fig,use_container_width=True,config={"displayModeBar":True,"scrollZoom":True})
st.caption("Hover to read exact coordinates. Use the toolbar to zoom, pan, reset or save the graph. The highlighted points follow your sidebar controls.")

# ---------- Full LSTM cell diagram ----------
st.divider()
st.markdown("## 3 · Full animated LSTM cell")
st.write("This is the complete single-cell pathway: the previous hidden state and current input feed the three sigmoid gates and the candidate pathway. The cell state travels along its own memory line.")
st.markdown('<div class="panel"><span style="color:#fb7185;font-weight:700">Forget</span> · <span style="color:#60a5fa;font-weight:700">Input</span> · <span style="color:#c4b5fd;font-weight:700">Candidate</span> · <span style="color:#e879f9;font-weight:700">Output</span> · <span style="color:#34d399;font-weight:700">Cell state</span> · <span style="color:#fbbf24;font-weight:700">Hidden state</span></div>',unsafe_allow_html=True)

# Values embedded into SVG are numeric, and all text labels are fixed literals.
svg = f'''<!DOCTYPE html><html><head><meta charset="utf-8"><style>
*{{box-sizing:border-box}}body{{margin:0;background:transparent;font-family:Arial,sans-serif}}.frame{{background:linear-gradient(145deg,#101b32,#172c4d);border:1px solid #35527a;border-radius:18px;padding:10px;color:#edf4ff}}svg{{width:100%;height:auto;display:block}}.wire{{fill:none;stroke:#7188aa;stroke-width:4;stroke-linecap:round;stroke-linejoin:round;opacity:.8}}.memory{{fill:none;stroke:#34d399;stroke-width:7;stroke-linecap:round;stroke-linejoin:round}}.label{{fill:#f1f6ff;font-size:15px;font-weight:bold;text-anchor:middle}}.small{{fill:#c4d3e9;font-size:12px;text-anchor:middle}}.value{{fill:#fff;font-size:14px;font-weight:bold;text-anchor:middle}}.gatebox{{stroke-width:2}}.pulse{{transform-box:fill-box;transform-origin:center;animation:pulse 2.2s ease-in-out infinite}}@keyframes pulse{{0%,100%{{filter:brightness(1)}}50%{{filter:brightness(1.35)}}}}
@keyframes along{{0%{{stroke-dashoffset:180;opacity:.2}}50%{{opacity:1}}100%{{stroke-dashoffset:0;opacity:.2}}}}.flow{{fill:none;stroke-width:5;stroke-linecap:round;stroke-dasharray:12 15;animation:along 2.8s linear infinite}}.p1{{stroke:#fb7185}}.p2{{stroke:#60a5fa;animation-delay:.45s}}.p3{{stroke:#c4b5fd;animation-delay:.9s}}.p4{{stroke:#e879f9;animation-delay:1.3s}}.p5{{stroke:#34d399;animation-delay:.2s}}.p6{{stroke:#fbbf24;animation-delay:1.1s}}
</style></head><body><div class="frame"><svg viewBox="0 0 1240 790" role="img" aria-label="Complete animated LSTM cell with forget, input, candidate, output gates, cell state and hidden state">
<defs><marker id="arr" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto"><path d="M0,0 L6,3 L0,6" fill="#91a9ca"/></marker><marker id="arrg" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto"><path d="M0,0 L6,3 L0,6" fill="#34d399"/></marker></defs>
<!-- outer cell boundary --> <rect x="175" y="35" width="1000" height="690" rx="28" fill="none" stroke="#49658d" stroke-width="2" stroke-dasharray="8 7"/><text x="675" y="25" class="small">LSTM MEMORY CELL · TIME STEP t</text>
<!-- inputs and concatenation -->
<rect x="20" y="285" width="125" height="76" rx="14" fill="#243e65" stroke="#8db5ee" stroke-width="2"/><text x="82" y="315" class="label">Previous h</text><text x="82" y="340" class="value">{prev_h:.2f}</text>
<rect x="20" y="405" width="125" height="76" rx="14" fill="#243e65" stroke="#8db5ee" stroke-width="2"/><text x="82" y="435" class="label">Input xₜ</text><text x="82" y="460" class="value">{x_t:.2f}</text>
<path class="wire" d="M145 323 H165 V383 H190 M145 443 H165 V383"/><rect x="190" y="342" width="105" height="82" rx="13" fill="#263b5b" stroke="#9bb5d8" stroke-width="2"/><text x="242" y="375" class="label">Concat</text><text x="242" y="399" class="small">[hₜ₋₁, xₜ]</text>
<path class="wire" d="M295 383 H325 V140 H365 M325 383 V285 H365 M325 383 V445 H365 M325 383 V590 H365" marker-end="url(#arr)"/>
<!-- forget gate -->
<rect x="365" y="92" width="180" height="100" rx="16" fill="#54283b" stroke="#fb7185" class="gatebox pulse"/><text x="455" y="121" class="label">FORGET GATE</text><text x="455" y="148" class="value">σ({zf:.1f}) = {f:.3f}</text><text x="455" y="172" class="small">retain old memory</text>
<!-- input gate -->
<rect x="365" y="235" width="180" height="100" rx="16" fill="#183f66" stroke="#60a5fa" class="gatebox pulse"/><text x="455" y="264" class="label">INPUT GATE</text><text x="455" y="291" class="value">σ({zi:.1f}) = {i:.3f}</text><text x="455" y="315" class="small">how much to write</text>
<!-- candidate -->
<rect x="365" y="395" width="180" height="100" rx="16" fill="#40345f" stroke="#c4b5fd" class="gatebox pulse"/><text x="455" y="424" class="label">CANDIDATE MEMORY</text><text x="455" y="451" class="value">tanh({zg:.1f}) = {g:.3f}</text><text x="455" y="475" class="small">new content proposal</text>
<!-- output -->
<rect x="365" y="540" width="180" height="100" rx="16" fill="#51265e" stroke="#e879f9" class="gatebox pulse"/><text x="455" y="569" class="label">OUTPUT GATE</text><text x="455" y="596" class="value">σ({zo:.1f}) = {o:.3f}</text><text x="455" y="620" class="small">expose cell memory</text>
<!-- old cell state and forget multiply -->
<rect x="20" y="80" width="125" height="78" rx="13" fill="#173d3a" stroke="#34d399" stroke-width="2"/><text x="82" y="110" class="label">Old Cₜ₋₁</text><text x="82" y="137" class="value">{prev_c:.2f}</text>
<path class="memory" d="M145 119 H205"/><circle cx="225" cy="119" r="20" fill="#174b43" stroke="#34d399" stroke-width="2"/><text x="225" y="125" class="label">×</text><path class="wire" d="M545 142 H585 V65 H225 V99" marker-end="url(#arr)"/><path class="wire" d="M245 119 H610 V325 H790" marker-end="url(#arr)"/><text x="575" y="126" class="small">{f:.2f} × {prev_c:.2f} = {kept:.2f}</text>
<!-- input x candidate multiply -->
<path class="wire" d="M545 285 H590 V365 H630" marker-end="url(#arr)"/><path class="wire" d="M545 445 H610 V385 H630" marker-end="url(#arr)"/><circle cx="655" cy="375" r="22" fill="#24466d" stroke="#93c5fd" stroke-width="2"/><text x="655" y="381" class="label">×</text><text x="655" y="420" class="small">{i:.2f} × {g:.2f} = {written:.2f}</text>
<!-- addition and new cell -->
<path class="wire" d="M675 142 H755 V325 H790" marker-end="url(#arr)"/><path class="wire" d="M677 375 H755 V345 H790" marker-end="url(#arr)"/><circle cx="815" cy="335" r="25" fill="#155e50" stroke="#34d399" stroke-width="2"/><text x="815" y="343" class="label">+</text>
<path class="memory" d="M840 335 H900" marker-end="url(#arrg)"/><rect x="900" y="285" width="165" height="105" rx="17" fill="#164e63" stroke="#67e8f9" stroke-width="2"/><text x="982" y="316" class="label">NEW CELL STATE</text><text x="982" y="348" class="value">Cₜ = {new_c:.3f}</text><text x="982" y="372" class="small">{kept:.3f} + {written:.3f}</text>
<!-- cell state tanh to output multiplication -->
<path class="wire" d="M982 390 V465 H850" marker-end="url(#arr)"/><rect x="740" y="445" width="110" height="62" rx="14" fill="#243e65" stroke="#93c5fd" stroke-width="2"/><text x="795" y="471" class="label">tanh</text><text x="795" y="492" class="small">{tanh_c:.3f}</text>
<path class="wire" d="M850 476 H875 V538 H900" marker-end="url(#arr)"/><path class="wire" d="M545 590 H655 V560 H878" marker-end="url(#arr)"/><circle cx="900" cy="560" r="22" fill="#51265e" stroke="#e879f9" stroke-width="2"/><text x="900" y="566" class="label">×</text><text x="900" y="602" class="small">{o:.3f} × {tanh_c:.3f}</text>
<path class="wire" d="M922 560 H1000" marker-end="url(#arr)"/><rect x="1000" y="515" width="155" height="100" rx="17" fill="#58421d" stroke="#fbbf24" stroke-width="2"/><text x="1077" y="548" class="label">HIDDEN STATE</text><text x="1077" y="579" class="value">hₜ = {new_h:.3f}</text>
<!-- moving dash overlays -->
<path class="flow p1" d="M145 119 H225 M545 142 H585 V65 H225 V99"/><path class="flow p2" d="M325 383 V285 H365"/><path class="flow p3" d="M325 383 V445 H365"/><path class="flow p4" d="M325 383 V590 H365"/><path class="flow p5" d="M840 335 H900 H1065"/><path class="flow p6" d="M922 560 H1000 H1155"/>
<text x="620" y="685" class="small">Moving dashed highlights show the active information pathways · change the controls to update every displayed calculation</text>
</svg></div></body></html>'''
components.html(svg, height=820, scrolling=False)

# ---------- Step-by-step calculations ----------
st.divider()
st.markdown("## 4 · Follow every calculation, in order")
st.caption("The numbers below are the exact values used in the animated diagram. Each step feeds into the next.")
steps = [
    ("01 · Forget gate", "Convert the forget-gate logit using sigmoid.", rf"f_t = \sigma(z_f) = \sigma({zf:.2f}) = {f:.3f}", f"Retained old memory: {f:.3f} × {prev_c:.2f} = {kept:.3f}", "#fb7185"),
    ("02 · Input gate", "Convert the input-gate logit using sigmoid.", rf"i_t = \sigma(z_i) = \sigma({zi:.2f}) = {i:.3f}", f"The gate controls how much candidate content is written.", "#60a5fa"),
    ("03 · Candidate memory", "Use tanh to create a candidate value between −1 and +1.", rf"\tilde{{C}}_t = \tanh(z_g) = \tanh({zg:.2f}) = {g:.3f}", f"Written candidate: {i:.3f} × {g:.3f} = {written:.3f}", "#c4b5fd"),
    ("04 · Update cell state", "Add retained memory and the new candidate information.", rf"C_t = f_t C_{{t-1}} + i_t\tilde{{C}}_t", rf"C_t = ({f:.3f} × {prev_c:.2f}) + ({i:.3f} × {g:.3f}) = {new_c:.3f}", "#34d399"),
    ("05 · Output gate", "Convert the output-gate logit using sigmoid.", rf"o_t = \sigma(z_o) = \sigma({zo:.2f}) = {o:.3f}", "The cell state is filtered before being exposed as the hidden state.", "#e879f9"),
    ("06 · Hidden state", "Pass the new cell state through tanh, then multiply by the output gate.", rf"h_t = o_t\tanh(C_t)", rf"h_t = {o:.3f} × \tanh({new_c:.3f}) = {o:.3f} × {tanh_c:.3f} = {new_h:.3f}", "#fbbf24"),
]
for title, desc, formula, calculation, color in steps:
    with st.expander(title, expanded=title.startswith("01") or title.startswith("04") or title.startswith("06")):
        st.markdown(f'<div class="kicker" style="color:{color}">{html.escape(desc)}</div>',unsafe_allow_html=True)
        st.latex(formula)
        st.markdown(f'<div class="formula"><b>Substitute the current values</b><br><span style="color:#e5edf9">{html.escape(calculation)}</span></div>',unsafe_allow_html=True)

# ---------- Summary and interpretation ----------
st.divider()
st.markdown("## 5 · Final state")
a,b,c,d = st.columns(4)
a.metric("Previous cell state",fmt(prev_c))
b.metric("Updated cell state · Cₜ",fmt(new_c),delta=f"{new_c-prev_c:+.3f}")
c.metric("tanh(Cₜ)",fmt(tanh_c))
d.metric("Hidden state · hₜ",fmt(new_h))
st.markdown('<div class="panel"><b>Remember the two main equations</b></div>',unsafe_allow_html=True)
left,right = st.columns(2)
with left:
    st.latex(r"C_t = f_t \odot C_{t-1} + i_t \odot \tilde{C}_t")
    st.caption("Cell state: retain selected old memory, then add selected candidate information.")
with right:
    st.latex(r"h_t = o_t \odot \tanh(C_t)")
    st.caption("Hidden state: expose a gated version of the updated cell memory.")

with st.expander("Important: what this visualizer simplifies"):
    st.write("A trained LSTM normally computes each gate logit from the concatenation of the current input xₜ and previous hidden state hₜ₋₁, multiplied by learned weights and shifted by a bias. Here, the four logits are exposed as sliders so you can isolate and understand each pathway. The diagram shows where xₜ and hₜ₋₁ enter, while the sliders let you control the resulting pre-activation values directly. This is an educational single-cell calculation, not a trained LSTM model.")

# ---------- Feedback section ----------
st.divider()
st.markdown("## 6 · Feedback & suggestions")
st.caption("Help us improve this interactive learning experience. Your feedback is appreciated.")

with st.form("lstm_feedback_form", clear_on_submit=True):
    rating = st.feedback("stars", key="lstm_feedback_rating")
    feedback_email = st.text_input("Email", placeholder="you@example.com", key="lstm_feedback_email")
    feedback_category = st.selectbox(
        "Feedback category",
        ["Learning experience", "Suggestion", "Bug / issue", "UI / design", "Other"],
        key="lstm_feedback_category"
    )
    feedback_message = st.text_area(
        "Your feedback",
        placeholder="Tell us what you liked, what could be improved, or report an issue…",
        height=130,
        key="lstm_feedback_message"
    )
    feedback_submit = st.form_submit_button("📩 Submit feedback", use_container_width=True)

if feedback_submit:
    if rating is None:
        st.warning("Please select a star rating before submitting.")
    elif not feedback_email.strip():
        st.warning("Please enter your email address.")
    elif not feedback_message.strip():
        st.warning("Please write a short feedback message.")
    else:
        from datetime import datetime
        import csv
        import os
        import smtplib
        from email.message import EmailMessage

        feedback_record = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "visualizer": "LSTM Interactive Lab",
            "rating": int(rating) + 1,
            "email": feedback_email.strip(),
            "category": feedback_category,
            "message": feedback_message.strip(),
        }
        smtp_host = os.getenv("SMTP_HOST", "smtp.gmail.com")
        smtp_port = int(os.getenv("SMTP_PORT", "587"))
        smtp_user = os.getenv("SMTP_USER", "")
        smtp_password = os.getenv("SMTP_PASSWORD", "")
        feedback_to = os.getenv("FEEDBACK_TO", smtp_user)

        if smtp_user and smtp_password and feedback_to:
            try:
                msg = EmailMessage()
                msg["Subject"] = f"LSTM Interactive Lab feedback · {feedback_record['rating']}/5 stars"
                msg["From"] = smtp_user
                msg["To"] = feedback_to
                msg["Reply-To"] = feedback_record["email"]
                msg.set_content(
                    f"Visualizer: {feedback_record['visualizer']}\n"
                    f"Submitted: {feedback_record['timestamp']}\n"
                    f"Rating: {feedback_record['rating']}/5\n"
                    f"Category: {feedback_record['category']}\n"
                    f"Email: {feedback_record['email']}\n\n"
                    f"Feedback:\n{feedback_record['message']}\n\n"
                    "Created by Shiven Watts\nUnder the guidance of Dr. Abhinay Kumar"
                )
                with smtplib.SMTP(smtp_host, smtp_port, timeout=20) as server:
                    server.starttls()
                    server.login(smtp_user, smtp_password)
                    server.send_message(msg)
                st.success("Thank you! Your feedback has been sent successfully.")
            except Exception as exc:
                st.error(f"Email sending failed ({exc}). Feedback will be saved locally instead.")
                local_path = "lstm_feedback.csv"
                file_exists = os.path.exists(local_path)
                with open(local_path, "a", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=list(feedback_record.keys()))
                    if not file_exists:
                        writer.writeheader()
                    writer.writerow(feedback_record)
                st.success("Feedback saved locally to lstm_feedback.csv.")
        else:
            local_path = "lstm_feedback.csv"
            file_exists = os.path.exists(local_path)
            with open(local_path, "a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(feedback_record.keys()))
                if not file_exists:
                    writer.writeheader()
                writer.writerow(feedback_record)
            st.success("Thank you! Feedback saved locally to lstm_feedback.csv. Email delivery is not configured yet.")

# ---------- Branded footer ----------
st.markdown(
    "<div style='text-align:center;color:#93a4bf;font-size:12px;padding:20px 0 6px;border-top:1px solid #263752;margin-top:28px'>"
    "<b>LSTM Interactive Lab</b><br>Created by Shiven Watts · Under the guidance of Dr. Abhinay Kumar<br>"
    "Interactive learning of Deep Learning concepts · Streamlit · NumPy · Plotly</div>",
    unsafe_allow_html=True
)
