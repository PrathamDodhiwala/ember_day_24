"""EMBER | educational cellular-automaton wildfire simulation."""
import io
import json
import zipfile
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="EMBER | Wildfire Simulation Lab", page_icon="🔥", layout="wide", initial_sidebar_state="expanded")
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@400;500;600;700&display=swap');
html,body,[class*='css'],.stApp{font-family:'DM Sans',sans-serif;color:#eaf0f8}
.stApp{background:radial-gradient(circle at 85% -10%,#24202a 0%,#0b1018 45%,#0b1018 100%)}
section[data-testid='stSidebar']{background:#101720;border-right:1px solid #29313c}
section[data-testid='stSidebar'] *{color:#eaf0f8!important}
section[data-testid='stSidebar'] [data-baseweb='select'] *,section[data-testid='stSidebar'] input{color:#eaf0f8!important}
[data-testid='stHeader']{background:transparent}
.block-container{padding-top:1.25rem;max-width:1600px;padding-bottom:3rem}
h1,h2,h3{font-family:'Space Grotesk',sans-serif!important;letter-spacing:-.035em}
.hero{background:linear-gradient(115deg,#1a212c,#151c26 62%,#2d1c1a);border:1px solid #38404a;border-radius:18px;padding:23px 28px;margin-bottom:18px}
.eyebrow{color:#ffad72;font-size:11px;letter-spacing:.19em;font-weight:800;text-transform:uppercase}
.hero-title{font:700 38px 'Space Grotesk',sans-serif;letter-spacing:-1.8px;margin:7px 0}
.hero-sub{color:#a9b5c6;font-size:14px;max-width:780px}
.panel{background:#151d28;border:1px solid #2a3441;border-radius:15px;padding:17px 20px;margin-bottom:13px}
.panel-kicker{font-size:11px;color:#ff9e65;letter-spacing:.15em;text-transform:uppercase;font-weight:700}
.panel-title{font:600 20px 'Space Grotesk',sans-serif;margin:7px 0}
.panel-copy{font-size:13px;color:#aebacc}
.metric{background:#151d28;border:1px solid #303b48;border-radius:14px;padding:16px 18px;min-height:111px}
.metric-name{color:#aebacc;font-size:12px;font-weight:600}
.metric-val{font:700 29px 'Space Grotesk',sans-serif;margin:9px 0 3px}
.metric-foot{color:#ffac75;font-size:11px}
.stButton>button[kind='primary']{background:#ff8a45;color:#14171b;border:0;font-weight:800}
.stButton>button{border-radius:9px;min-height:40px}
div[data-testid='stSelectbox'] label,div[data-testid='stSlider'] label,div[data-testid='stNumberInput'] label,div[data-testid='stCheckbox'] label{color:#e4ebf5!important}
[data-baseweb='select']>div,div[data-testid='stNumberInput'] input{background:#1d2834!important;color:#eaf0f8!important;border-color:#394657!important}
[data-baseweb='popover'] *,[role='listbox'] *{color:#eaf0f8!important}
[data-baseweb='popover'],[role='listbox']{background:#1d2834!important}
[data-testid='stAlert']{background:#202a36!important;color:#eaf0f8!important}
[data-testid='stAlert'] *{color:#eaf0f8!important}
[data-testid='stMetric']{background:#151d28;border:1px solid #303b48;padding:12px;border-radius:12px}
hr{border-color:#303b48!important}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

SIZE = 52
PALETTE = [[0.0,'#111a24'],[0.16,'#203629'],[0.37,'#3c633e'],[0.59,'#9c8d45'],[0.8,'#d0aa58'],[1,'#d8c5a1']]
FIRE_COLORS = [[0,'#16202b'],[0.24,'#16202b'],[0.25,'#234634'],[0.49,'#234634'],[0.5,'#3d4145'],[0.74,'#3d4145'],[0.75,'#ff6b2d'],[1,'#ffb148']]

def terrain(seed, n=SIZE):
    rng=np.random.default_rng(seed)
    raw=rng.random((n,n))
    smooth=raw.copy()
    for _ in range(5):
        smooth=(smooth+np.roll(smooth,1,0)+np.roll(smooth,-1,0)+np.roll(smooth,1,1)+np.roll(smooth,-1,1))/5
    vegetation=np.clip((smooth-smooth.min())/(np.ptp(smooth)+1e-9)*0.82+0.12,0,1)
    moisture=np.clip(.2+.5*(1-vegetation)+rng.normal(0,.055,(n,n)),0,1)
    return vegetation,moisture

def simulate(seed=24,wind_dir=0,wind_strength=.45,dryness=.55,firebreak=0,steps=35,ignition='Center'):
    veg,wet=terrain(seed)
    n=veg.shape[0]
    rng=np.random.default_rng(seed+103)
    state=np.zeros((n,n),dtype=np.uint8)
    state[veg>.19]=1
    if firebreak:
        # A vertical corridor; one of several idealised firebreak geometries.
        c=n//2+9
        state[:,max(0,c-firebreak//2):min(n,c+(firebreak+1)//2)]=0
    if ignition=='West edge': pos=(n//2,5)
    elif ignition=='North edge':pos=(5,n//2)
    else:pos=(n//2,n//2-10)
    state[pos]=3
    history=[state.copy()]
    burning=[1]
    for _ in range(steps):
        prev=state.copy()
        nxt=prev.copy()
        burning_cells=np.argwhere(prev==3)
        for r,c in burning_cells:
            nxt[r,c]=2
            for dr in (-1,0,1):
                for dc in (-1,0,1):
                    if dr==0 and dc==0:continue
                    rr,cc=r+dr,c+dc
                    if not(0<=rr<n and 0<=cc<n) or prev[rr,cc]!=1:continue
                    angle=np.arctan2(dr,dc)
                    alignment=np.cos(angle-np.deg2rad(wind_dir))
                    wind_factor=np.clip(1+wind_strength*alignment,0.12,2)
                    p=np.clip((.13+.35*veg[rr,cc])*(.35+dryness)*(1-.55*wet[rr,cc])*wind_factor/(1.35 if dr and dc else 1),0,.95)
                    if rng.random()<p:nxt[rr,cc]=3
        state=nxt
        history.append(state.copy())
        burning.append(int(np.count_nonzero(state==3)))
    return np.stack(history),veg,wet,np.array(burning)

def chart_base(fig,height=440):
    fig.update_layout(template='plotly_dark',paper_bgcolor='#151d28',plot_bgcolor='#151d28',font=dict(color='#dce6f2',family='DM Sans'),margin=dict(l=18,r=18,t=30,b=18),height=height,legend=dict(orientation='h',y=1.12,x=0))
    return fig

def heatmap(data,colors,title,zmin=None,zmax=None):
    fig=go.Figure(go.Heatmap(z=data,colorscale=colors,zmin=zmin,zmax=zmax,showscale=False,hovertemplate='Row %{y} · Column %{x}<br>Value %{z}<extra></extra>'))
    fig.update_layout(title=dict(text=title,font=dict(size=15)),xaxis=dict(visible=False,scaleanchor='y'),yaxis=dict(visible=False,autorange='reversed'))
    return chart_base(fig,510)

def plot_timeline(history):
    burnt=(history==2).sum(axis=(1,2)); active=(history==3).sum(axis=(1,2))
    fig=go.Figure()
    fig.add_trace(go.Scatter(x=np.arange(len(burnt)),y=burnt,mode='lines',name='Burned cells',line=dict(color='#ff9858',width=3),fill='tozeroy',fillcolor='rgba(255,152,88,.12)'))
    fig.add_trace(go.Scatter(x=np.arange(len(active)),y=active,mode='lines',name='Active fire',line=dict(color='#ffd57c',width=2)))
    fig.update_layout(xaxis_title='Simulation step',yaxis_title='Grid cells')
    return chart_base(fig,330)

with st.sidebar:
    st.markdown('<div class="eyebrow">FIELD OPERATIONS / 024</div><h2 style="margin:8px 0 4px">🔥 EMBER</h2><div style="color:#9caabd;font-size:12px;margin-bottom:20px">WILDFIRE SIMULATION LAB</div>',unsafe_allow_html=True)
    page=st.radio('WORKSPACE',['◈  Live simulation','▦  Terrain intelligence','⇄  Scenario comparison','▤  Data & export'],label_visibility='collapsed')
    st.divider()
    st.markdown('<div class="eyebrow">SIMULATION PARAMETERS</div>',unsafe_allow_html=True)
    seed=st.number_input('Terrain seed',min_value=1,max_value=99999,value=24,step=1)
    wind_dir=st.select_slider('Wind direction',options=[0,45,90,135,180,225,270,315],value=0,format_func=lambda v:f'{v}°')
    wind_strength=st.slider('Wind strength',0.0,1.0,0.55,.05)
    dryness=st.slider('Dryness',0.0,1.0,0.65,.05)
    firebreak=st.slider('Firebreak width (cells)',0,8,0)
    ignition=st.selectbox('Ignition point',['Center','West edge','North edge'])
    steps=st.slider('Simulation duration',10,80,45,5)
    st.caption('Synthetic environment · Not for emergency decisions')

history,veg,wet,active=simulate(seed,wind_dir,wind_strength,dryness,firebreak,steps,ignition)
final=history[-1]
burned=int(np.count_nonzero(final==2)); total=int(np.count_nonzero(history[0]!=0)); peak=int(active.max()); pct=burned/max(total,1)*100
st.markdown('<div class="hero"><div class="eyebrow">SIMULATION OPERATIONS  /  DAY 24</div><div class="hero-title">EMBER <span style="color:#ff9358">/</span> Wildfire intelligence</div><div class="hero-sub">Explore fire propagation across a synthetic landscape. Tune wind, dryness and firebreaks to understand how assumptions change simulated outcomes.</div></div>',unsafe_allow_html=True)

if page.startswith('◈'):
    a,b,c,d=st.columns(4)
    for col,name,val,foot in [(a,'SIMULATED BURNED AREA',f'{pct:.1f}%','of initially burnable grid'),(b,'BURNED CELLS',f'{burned:,}',f'{SIZE} × {SIZE} grid'),(c,'PEAK ACTIVE FIRE',str(peak),'simultaneous burning cells'),(d,'SIMULATION HORIZON',str(steps),'discrete time steps')]:
        col.markdown(f'<div class="metric"><div class="metric-name">{name}</div><div class="metric-val">{val}</div><div class="metric-foot">{foot}</div></div>',unsafe_allow_html=True)
    st.write('')
    left,right=st.columns([1.9,1],gap='medium')
    with left:
        st.markdown('<div class="panel-kicker">01 / SPATIAL SIMULATOR</div>',unsafe_allow_html=True)
        t=st.slider('Scrub simulation timeline',0,steps,steps,key='scrub')
        st.plotly_chart(heatmap(history[t],FIRE_COLORS,f'Fire front · Step {t}',0,3),use_container_width=True)
        st.caption('Dark = non-burnable · Green = vegetation · Grey = burned · Orange = active fire')
    with right:
        st.markdown('<div class="panel-kicker">02 / FIELD INTELLIGENCE</div>',unsafe_allow_html=True)
        st.markdown('<div class="panel"><div class="panel-kicker">MODEL STATUS</div><div class="panel-title">Synthetic scenario</div><div class="panel-copy">A stochastic cellular automaton. Spread probabilities respond to vegetation, moisture, wind alignment, and nearby burning cells.</div></div>',unsafe_allow_html=True)
        st.metric('Active fire at selected step',int(np.count_nonzero(history[t]==3)))
        st.metric('Burned by selected step',int(np.count_nonzero(history[t]==2)))
        st.metric('Vegetation mean',f'{veg.mean():.2f}')
        st.info('This is a teaching model. It excludes slope, fuels, weather forecasts, suppression operations and real-world calibration.')
    st.markdown('<div class="panel-kicker">03 / PROPAGATION TELEMETRY</div>',unsafe_allow_html=True)
    st.plotly_chart(plot_timeline(history),use_container_width=True)

elif page.startswith('▦'):
    st.markdown('### Terrain intelligence')
    st.caption('Inspect the synthetic landscape inputs that influence spread probabilities.')
    a,b=st.columns(2)
    with a:st.plotly_chart(heatmap(veg,PALETTE,'Vegetation density',0,1),use_container_width=True)
    with b:st.plotly_chart(heatmap(wet,[[0,'#3b281d'],[.5,'#63857d'],[1,'#6bcde5']],'Baseline moisture',0,1),use_container_width=True)
    a,b,c=st.columns(3)
    a.metric('Mean vegetation',f'{veg.mean():.3f}')
    b.metric('Mean baseline moisture',f'{wet.mean():.3f}')
    c.metric('Non-burnable cells',int(np.count_nonzero(history[0]==0)))
    st.markdown('### Spatial input distributions')
    fig=go.Figure()
    fig.add_trace(go.Histogram(x=veg.ravel(),name='Vegetation',opacity=.75,marker_color='#ff9458',nbinsx=32))
    fig.add_trace(go.Histogram(x=wet.ravel(),name='Moisture',opacity=.65,marker_color='#55b9ca',nbinsx=32))
    fig.update_layout(barmode='overlay',xaxis_title='Normalized value',yaxis_title='Cell count')
    st.plotly_chart(chart_base(fig,330),use_container_width=True)

elif page.startswith('⇄'):
    st.markdown('### Scenario comparison')
    st.caption('Compare outcomes with identical terrain and ignition settings. Each run is stochastic, so outcomes can vary with random seeds.')
    ca,cb=st.columns(2)
    with ca:
        st.markdown('**Scenario A — current configuration**')
        st.write(f'Wind {wind_strength:.2f} · Dryness {dryness:.2f} · Firebreak {firebreak}')
    with cb:
        st.markdown('**Scenario B — intervention**')
        alt_dry=st.slider('Scenario B dryness',0.,1.,max(0.,round(dryness-.25,2)),.05)
        alt_break=st.slider('Scenario B firebreak',0,8,max(firebreak,4))
    alt,_,_,_=simulate(seed,wind_dir,wind_strength,alt_dry,alt_break,steps,ignition)
    x,y=st.columns(2)
    with x:st.plotly_chart(heatmap(final,FIRE_COLORS,'Scenario A · final extent',0,3),use_container_width=True)
    with y:st.plotly_chart(heatmap(alt[-1],FIRE_COLORS,'Scenario B · final extent',0,3),use_container_width=True)
    a_burn=int((alt[-1]==2).sum())
    st.markdown('<div class="panel-kicker">COMPARATIVE OUTCOMES</div>',unsafe_allow_html=True)
    m1,m2,m3=st.columns(3)
    m1.metric('Scenario A burned',f'{burned:,} cells')
    m2.metric('Scenario B burned',f'{a_burn:,} cells')
    m3.metric('Difference B − A',f'{a_burn-burned:+,} cells')
    st.warning('Scenario comparisons illustrate model sensitivity, not validated mitigation effectiveness. Repeat runs across many seeds before drawing even simulated conclusions.')

else:
    st.markdown('### Data & export')
    st.caption('Download simulation outputs and metadata for reproducible analysis.')
    yy,xx=np.indices(final.shape)
    df=pd.DataFrame({'row':yy.ravel(),'column':xx.ravel(),'vegetation':veg.ravel().round(5),'baseline_moisture':wet.ravel().round(5),'final_state':final.ravel()})
    state_names={0:'Non-burnable',1:'Unburned',2:'Burned',3:'Burning'}
    df['state_label']=df['final_state'].map(state_names)
    st.dataframe(df.head(150),use_container_width=True,hide_index=True)
    settings={'seed':seed,'wind_direction_degrees':wind_dir,'wind_strength':wind_strength,'dryness':dryness,'firebreak_width':firebreak,'ignition':ignition,'steps':steps,'burned_cells':burned,'burned_pct_of_initially_burnable':round(pct,3),'model':'synthetic stochastic cellular automaton','disclaimer':'not for real-world wildfire forecasting'}
    timeline=pd.DataFrame({'step':np.arange(steps+1),'burned_cells':(history==2).sum(axis=(1,2)),'burning_cells':active})
    c1,c2,c3=st.columns(3)
    c1.download_button('Download spatial CSV',df.to_csv(index=False).encode(),'ember_spatial.csv','text/csv',use_container_width=True)
    c2.download_button('Download timeline CSV',timeline.to_csv(index=False).encode(),'ember_timeline.csv','text/csv',use_container_width=True)
    c3.download_button('Download scenario JSON',json.dumps(settings,indent=2).encode(),'ember_scenario.json','application/json',use_container_width=True)
    st.markdown('### Data dictionary')
    st.write('`final_state`: 0 = non-burnable, 1 = unburned vegetation, 2 = burned, 3 = actively burning. Each cell is a dimensionless grid unit; no geographic coordinates or real-world area are implied.')

st.markdown('<div style="color:#738396;font-size:11px;margin-top:24px;border-top:1px solid #2b3542;padding-top:12px">EMBER / DAY 24 — EDUCATIONAL SIMULATION · SYNTHETIC DATA · NOT AN EMERGENCY DECISION TOOL</div>',unsafe_allow_html=True)
