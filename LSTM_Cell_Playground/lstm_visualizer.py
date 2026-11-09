import streamlit as st
import numpy as np
import plotly.graph_objects as go
import streamlit.components.v1 as components
import html

st.set_page_config(page_title="LSTM Interactive Lab", page_icon="🧠", layout="wide")

def sigmoid(x):
    x = np.clip(x, -60, 60)
    return 1.0 / (1.0 + np.exp(-x))

def sigmoid_label(v):
    if v < 0.05:
        return "Almost OFF — very little information passes"
    if v > 0.95:
        return "Almost ON — most information passes"
    return "PARTLY OPEN — some information passes"

st.markdown("""
<style>
.block-container {max-width:1500px;padding-top:1.3rem;padding-bottom:3rem}
.hero {padding:1.5rem 1.8rem;border-radius:20px;color:white;
background:linear-gradient(115deg,#101b3f,#2458c5 65%,#06a6a6);margin-bottom:1rem}
.hero h1 {font-size:2.25rem;margin:0}.hero p{margin:.45rem 0 0;opacity:.9}
div[data-testid="stMetric"] {background:#f5f7fb;padding:12px 15px;border:1px solid #e5eaf2;border-radius:14px}
.explain {padding:14px 16px;border-radius:13px;background:#eef5ff;border-left:4px solid #3978e7;color:#172554}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
<h1>🧠 LSTM Interactive Lab</h1>
<p>Move the controls. Watch information flow. Understand exactly what each gate does.</p>
</div>
""", unsafe_allow_html=True)

st.markdown("### 1 · Set the information entering the LSTM")
st.write("In a real LSTM, each gate first calculates a number (called a logit or pre-activation), then sigmoid converts it into a value between 0 and 1.")

with st.sidebar:
    st.header("Control the LSTM")
    st.caption("Change the gate's pre-sigmoid input. The gate value is calculated automatically.")
    zf = st.slider("Forget gate input (zᶠ)", -8.0, 8.0, 1.4, 0.1)
    zi = st.slider("Input gate input (zⁱ)", -8.0, 8.0, 0.8, 0.1)
    zo = st.slider("Output gate input (zᵒ)", -8.0, 8.0, 1.0, 0.1)
    zg = st.slider("Candidate input (zᵍ)", -5.0, 5.0, 0.7, 0.1)
    st.divider()
    prev_c = st.slider("Previous cell memory (Cₜ₋₁)", -5.0, 5.0, 2.0, 0.1)
    st.caption("Try setting a gate input to −8, 0, and +8 to see sigmoid's behaviour.")

f = float(sigmoid(zf))
i = float(sigmoid(zi))
o = float(sigmoid(zo))
g = float(np.tanh(zg))
kept = f * prev_c
written = i * g
new_c = kept + written
tanh_c = float(np.tanh(new_c))
new_h = o * tanh_c

# Gate status and formula
st.markdown("### 2 · Watch sigmoid turn a number into a gate")
cols = st.columns(3)
for col, name, z, value, color in [
    (cols[0], "FORGET GATE", zf, f, "#ef4444"),
    (cols[1], "INPUT GATE", zi, i, "#2563eb"),
    (cols[2], "OUTPUT GATE", zo, o, "#a855f7")
]:
    with col:
        st.metric(name, f"{value:.3f}", f"sigmoid({z:.1f})")
        st.progress(float(value))
        st.caption(sigmoid_label(value))

# sigmoid curve with moving point
x = np.linspace(-8, 8, 400)
y = sigmoid(x)
fig = go.Figure()
fig.add_trace(go.Scatter(x=x, y=y, mode="lines", name="Sigmoid curve",
                         line=dict(color="#2563eb", width=4)))
fig.add_trace(go.Scatter(x=[zf,zi,zo], y=[f,i,o], mode="markers+text",
                         text=["Forget","Input","Output"], textposition="top center",
                         marker=dict(size=13, color=["#ef4444","#2563eb","#a855f7"],
                                     line=dict(color="white",width=2)),
                         name="Your gate values"))
fig.add_hline(y=0.5, line_dash="dot", line_color="#94a3b8")
fig.add_annotation(x=0, y=0.53, text="At input 0 → sigmoid = 0.5",
                   showarrow=False, font=dict(color="#475569",size=11))
fig.update_layout(height=340, xaxis_title="Input to sigmoid (z)", yaxis_title="Gate value",
                  yaxis=dict(range=[-0.04,1.08]), margin=dict(l=15,r=15,t=25,b=15),
                  legend=dict(orientation="h",y=-.25),plot_bgcolor="white",paper_bgcolor="white")
st.plotly_chart(fig,use_container_width=True,config={"displayModeBar":False})

with st.expander("Why does sigmoid give values near 0 or 1? Open this"):
    st.latex(r"\\sigma(z)=\\frac{1}{1+e^{-z}}")
    st.markdown("""
    - A **large negative** input makes `e⁻ᶻ` very large, so the fraction gets close to **0**.
    - An input of **0** gives `1 / (1 + 1) = 0.5`.
    - A **large positive** input makes `e⁻ᶻ` very small, so the fraction gets close to **1**.

    Important: sigmoid does **not** normally output exactly 0 or 1 for finite inputs. It approaches those values asymptotically. A gate value of 0.02 means almost closed; 0.98 means almost open.
    """)
    examples = [( -8, sigmoid(-8)),(-4,sigmoid(-4)),(0,sigmoid(0)),(4,sigmoid(4)),(8,sigmoid(8))]
    st.table({"Input z":[a for a,b in examples],"Sigmoid(z)":[f"{b:.4f}" for a,b in examples]})

st.divider()
st.markdown("### 3 · Animated LSTM cell: watch the information move")
st.write("The moving particles represent information travelling along each pathway. Their amount/brightness changes with the gate value.")

# Animated SVG using CSS keyframes; values are calculated in Python and embedded safely.
def particle_style(name, delay, duration="2.8s"):
    return f"animation: travel-{name} {duration} linear {delay} infinite;"
def opacity(v):
    return max(0.08, min(1.0, v))
svg_html = f"""
<!DOCTYPE html><html><head><style>
*{{box-sizing:border-box}} body{{margin:0;background:transparent;font-family:Arial,sans-serif}}
.wrap{{background:linear-gradient(145deg,#101a35,#172b50);border:1px solid #263e68;border-radius:18px;padding:12px;color:#eaf2ff}}
svg{{width:100%;height:auto;display:block}}
.track{{fill:none;stroke:#6680a8;stroke-width:5;stroke-linecap:round;opacity:.55}}
.node{{stroke-width:2}}
.label{{fill:#edf4ff;font-size:15px;font-weight:700;text-anchor:middle}}
.sub{{fill:#b7c9e8;font-size:12px;text-anchor:middle}}
.value{{fill:#fff;font-size:15px;font-weight:bold;text-anchor:middle}}
.particle{{filter:drop-shadow(0 0 5px currentColor)}}
@keyframes flowA{{0%{{transform:translate(0px,0px);opacity:0}}10%{{opacity:1}}90%{{opacity:1}}100%{{transform:translate(230px,0px);opacity:0}}}}
@keyframes flowB{{0%{{transform:translate(0px,0px);opacity:0}}10%{{opacity:1}}90%{{opacity:1}}100%{{transform:translate(230px,0px);opacity:0}}}}
@keyframes flowC{{0%{{transform:translate(0px,0px);opacity:0}}10%{{opacity:1}}90%{{opacity:1}}100%{{transform:translate(220px,0px);opacity:0}}}}
@keyframes pulse{{0%,100%{{transform:scale(1)}}50%{{transform:scale(1.06)}}}}
.gate{{transform-box:fill-box;transform-origin:center;animation:pulse 2s ease-in-out infinite}}
.dot1{{animation:flowA 2.8s linear infinite}} .dot2{{animation:flowA 2.8s linear .7s infinite}}
.dot3{{animation:flowA 2.8s linear 1.4s infinite}}
.dot4{{animation:flowB 2.8s linear .3s infinite}} .dot5{{animation:flowB 2.8s linear 1.1s infinite}}
.dot6{{animation:flowC 2.8s linear .5s infinite}}
</style></head><body>
<div class="wrap">
<svg viewBox="0 0 1000 470" role="img" aria-label="Animated LSTM information flow">
  <path class="track" d="M65 125 H280"/>
  <path class="track" d="M65 340 H280"/>
  <path class="track" d="M400 125 H570 Q620 125 650 210"/>
  <path class="track" d="M400 340 H570 Q620 340 650 260"/>
  <path class="track" d="M730 235 H850"/>
  <path class="track" d="M850 235 V365"/>
  <rect x="15" y="80" width="105" height="90" rx="15" fill="#243d65" stroke="#8aa6d6"/>
  <text x="67" y="112" class="label">Old memory</text><text x="67" y="140" class="value">{prev_c:.2f}</text>
  <rect x="175" y="80" width="115" height="90" rx="15" fill="#5b2635" stroke="#fb7185" class="gate"/>
  <text x="232" y="112" class="label">Forget</text><text x="232" y="140" class="value">{f:.2f}</text>
  <text x="232" y="190" class="sub">retains {kept:.2f}</text>
  <rect x="15" y="295" width="105" height="90" rx="15" fill="#3b315b" stroke="#c4b5fd"/>
  <text x="67" y="327" class="label">Candidate</text><text x="67" y="355" class="value">{g:.2f}</text>
  <rect x="175" y="295" width="115" height="90" rx="15" fill="#173f64" stroke="#60a5fa" class="gate"/>
  <text x="232" y="327" class="label">Input</text><text x="232" y="355" class="value">{i:.2f}</text>
  <text x="232" y="405" class="sub">writes {written:.2f}</text>
  <rect x="365" y="180" width="140" height="110" rx="18" fill="#155e58" stroke="#5eead4" stroke-width="2"/>
  <text x="435" y="215" class="label">Cell update</text><text x="435" y="247" class="value">+ </text><text x="435" y="270" class="sub">kept + written</text>
  <rect x="575" y="180" width="150" height="110" rx="18" fill="#164e63" stroke="#67e8f9" stroke-width="2"/>
  <text x="650" y="215" class="label">New memory</text><text x="650" y="250" class="value">{new_c:.2f}</text>
  <rect x="790" y="180" width="120" height="110" rx="18" fill="#51245d" stroke="#e879f9" class="gate"/>
  <text x="850" y="215" class="label">Output</text><text x="850" y="250" class="value">{o:.2f}</text>
  <text x="850" y="310" class="sub">hidden = {new_h:.2f}</text>
  <circle class="particle dot1" cx="130" cy="125" r="8" fill="#fb7185" style="opacity:{opacity(f):.2f}"/>
  <circle class="particle dot2" cx="130" cy="125" r="6" fill="#fda4af" style="opacity:{opacity(f):.2f}"/>
  <circle class="particle dot3" cx="130" cy="125" r="5" fill="#fecdd3" style="opacity:{opacity(f):.2f}"/>
  <circle class="particle dot4" cx="130" cy="340" r="8" fill="#60a5fa" style="opacity:{opacity(i):.2f}"/>
  <circle class="particle dot5" cx="130" cy="340" r="6" fill="#93c5fd" style="opacity:{opacity(i):.2f}"/>
  <circle class="particle dot6" cx="745" cy="235" r="7" fill="#e879f9" style="opacity:{opacity(o):.2f}"/>
  <text x="500" y="35" class="label">CELL STATE PATHWAY</text>
  <text x="500" y="455" class="sub">Particle brightness indicates how open the gate is • adjust sliders to update the flow</text>
</svg></div></body></html>
"""
components.html(svg_html, height=510, scrolling=False)

st.divider()
st.markdown("### 4 · See the cell-state arithmetic")
a,b,c = st.columns(3)
a.metric("Old memory retained", f"{kept:.3f}", f"{f:.2f} × {prev_c:.2f}")
b.metric("New information written", f"{written:.3f}", f"{i:.2f} × {g:.2f}")
c.metric("Updated cell state", f"{new_c:.3f}")
st.latex(r"C_t = f_t C_{t-1} + i_t\\tilde{C}_t")
st.markdown(f"`Cₜ = ({f:.3f} × {prev_c:.2f}) + ({i:.3f} × {g:.3f}) = {new_c:.3f}`")

d,e = st.columns(2)
d.metric("tanh(new cell state)", f"{tanh_c:.3f}")
e.metric("New hidden state", f"{new_h:.3f}", f"{o:.3f} × {tanh_c:.3f}")
st.latex(r"h_t = o_t\\tanh(C_t)")

st.markdown("### 5 · Try these experiments")
with st.expander("Experiment A: close the forget gate"):
    st.write("Move forget gate input zᶠ to −8. Sigmoid becomes close to 0, so almost none of the previous cell memory is retained.")
with st.expander("Experiment B: open the input gate"):
    st.write("Move input gate input zⁱ to +8. Sigmoid becomes close to 1, so nearly all candidate memory is written into the cell state.")
with st.expander("Experiment C: output gate nearly closed"):
    st.write("Move output gate input zᵒ to −8. The cell state still exists, but only a small amount is exposed through the hidden state.")
st.info("Important distinction: the sliders control the numbers entering sigmoid. Sigmoid produces the gate values. In a trained LSTM, the network learns those pre-sigmoid values from the input, previous hidden state, and trainable weights.")
