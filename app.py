import json
import streamlit as st
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, QED
from src.filtering import filter_dataframe

st.set_page_config(page_title="PharmaGraph AI — Molecular Discovery", page_icon="🧬", layout="wide", initial_sidebar_state="collapsed")

st.markdown(r"""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Manrope:wght@400;500;600;700;800&family=Space+Grotesk:wght@400;500;600;700&display=swap');
:root{--bg:#070b17;--ink:#f2f5ff;--muted:#a0abc5;--teal:#55efd0;--violet:#a89bff;--pink:#ff8ea8;--gold:#f4d18a;--line:rgba(179,195,235,.16)}
html,body,[class*="css"]{font-family:'Manrope',sans-serif;color:var(--ink)}
.stApp{background:radial-gradient(ellipse at 75% 8%,rgba(73,73,160,.22),transparent 30%),radial-gradient(ellipse at 12% 35%,rgba(34,172,154,.12),transparent 30%),linear-gradient(145deg,#070b17,#0b1022 55%,#080d1a);color:var(--ink)}
.block-container{max-width:1440px;padding:1.1rem 3.2rem 4rem}
[data-testid="stHeader"]{background:transparent}
[data-testid="stSidebar"]{display:none}
/* navigation */
div[role="radiogroup"]{display:flex;justify-content:flex-end;gap:7px;flex-wrap:wrap}
div[role="radiogroup"] label{background:rgba(17,27,49,.72);border:1px solid var(--line);border-radius:999px;padding:7px 15px!important;color:#c6d0e8!important;font-size:12px!important}
div[role="radiogroup"] label:has(input:checked){background:rgba(72,224,193,.14);border-color:rgba(85,239,208,.55);color:var(--teal)!important}
div[role="radiogroup"] label>div:first-child{display:none}
.brand{font:700 18px 'Space Grotesk';letter-spacing:-.7px;color:#f7f8ff}.brand span{color:var(--teal)}
.topline{display:flex;justify-content:space-between;align-items:center;padding:7px 0 18px;border-bottom:1px solid var(--line);margin-bottom:34px}
.eyebrow{font:11px 'DM Mono';letter-spacing:2.4px;text-transform:uppercase;color:var(--teal)}
.hero-wrap{position:relative;min-height:490px;display:flex;align-items:center;overflow:hidden;border:1px solid rgba(153,177,224,.17);border-radius:30px;padding:55px 5%;background:linear-gradient(110deg,rgba(14,24,46,.96) 0%,rgba(17,22,49,.78) 55%,rgba(29,24,65,.64) 100%);box-shadow:0 35px 100px rgba(0,0,0,.28);isolation:isolate}
.hero-wrap:before{content:'';position:absolute;inset:0;background:linear-gradient(115deg,transparent 20%,rgba(91,232,207,.035) 50%,transparent 80%);pointer-events:none}
.hero-copy{position:relative;z-index:3;max-width:650px}.hero h1{font:700 clamp(42px,6vw,76px)/.99 'Space Grotesk';letter-spacing:-4.5px;color:#f7f8ff;margin:17px 0 19px}.hero h1 em{font-style:normal;color:var(--teal)}.hero p{font-size:15px;line-height:1.8;color:#aab7d2;max-width:570px}
.hero-orbit{position:absolute;right:2%;top:4%;width:48%;height:92%;z-index:1;perspective:900px;pointer-events:none}.orbital{position:absolute;inset:10%;border:1px solid rgba(87,232,207,.22);border-radius:50%;transform:rotateX(68deg) rotateZ(-25deg);box-shadow:0 0 55px rgba(65,214,193,.08),inset 0 0 55px rgba(65,214,193,.06);animation:orbit 18s linear infinite}.orbital.two{inset:20% 3%;transform:rotateX(70deg) rotateZ(45deg);border-color:rgba(169,154,255,.22);animation-duration:25s;animation-direction:reverse}.orbital.three{inset:30% 14%;transform:rotateY(67deg) rotateZ(20deg);border-color:rgba(255,142,168,.22);animation-duration:32s}.core{position:absolute;left:50%;top:48%;width:112px;height:112px;border-radius:50%;transform:translate(-50%,-50%);background:radial-gradient(circle at 32% 27%,#e5fff9 0,#6bf0d6 12%,#249e9c 34%,#1c2b59 72%,#0a1024 100%);box-shadow:0 0 38px rgba(85,239,208,.55),0 0 110px rgba(85,239,208,.22);animation:float 5s ease-in-out infinite}.node{position:absolute;width:22px;height:22px;border-radius:50%;background:radial-gradient(circle at 30% 25%,#fff,#9f9aff 35%,#554baf 75%);box-shadow:0 0 24px rgba(169,154,255,.55)}.node.n1{left:18%;top:25%}.node.n2{right:13%;top:30%;background:radial-gradient(circle at 30% 25%,#fff,#ff9eb6 35%,#a13e72 75%)}.node.n3{left:25%;bottom:17%;width:15px;height:15px}.node.n4{right:20%;bottom:12%;width:17px;height:17px;background:radial-gradient(circle at 30% 25%,#fff,#f6d68f 35%,#9d7236 75%)}
@keyframes orbit{to{transform:rotateX(68deg) rotateZ(335deg)}}@keyframes float{50%{transform:translate(-50%,-58%) scale(1.04)}}
.cta-note{display:inline-flex;gap:9px;align-items:center;border:1px solid rgba(85,239,208,.25);background:rgba(85,239,208,.07);color:var(--teal);border-radius:99px;padding:9px 14px;font:10px 'DM Mono';letter-spacing:1.2px;margin-top:20px}
.pillrow{display:flex;gap:9px;flex-wrap:wrap;margin-top:25px}.pill{border:1px solid var(--line);border-radius:99px;padding:7px 11px;color:#c5d0e7;font:10px 'DM Mono';background:rgba(255,255,255,.025)}
.section-kicker{font:10px 'DM Mono';letter-spacing:2px;color:var(--teal);text-transform:uppercase;margin:42px 0 9px}.section-heading{font:600 clamp(27px,3vw,40px)/1.15 'Space Grotesk';letter-spacing:-1.6px;color:#f3f5ff;margin:0 0 9px}.section-desc{color:#9ba8c3;font-size:13px;line-height:1.7;max-width:700px}
.feature{height:100%;min-height:190px;padding:22px;border:1px solid var(--line);border-radius:20px;background:linear-gradient(145deg,rgba(22,34,60,.85),rgba(13,20,39,.92));transform:perspective(900px) rotateX(2deg);transition:transform .25s,border-color .25s;box-shadow:0 18px 40px rgba(0,0,0,.14)}.feature:hover{transform:perspective(900px) rotateX(0) translateY(-5px);border-color:rgba(85,239,208,.38)}.feature-no{font:11px 'DM Mono';color:var(--teal)}.feature h3{font:600 18px 'Space Grotesk';color:#f4f6ff;margin:18px 0 7px}.feature p{font-size:12px;line-height:1.7;color:#9ba8c3;margin:0}
.glass{border:1px solid var(--line);border-radius:23px;padding:23px;background:linear-gradient(145deg,rgba(19,31,55,.88),rgba(12,19,37,.92));box-shadow:0 25px 55px rgba(0,0,0,.18)}.micro{font:10px 'DM Mono';letter-spacing:1.5px;color:var(--teal);text-transform:uppercase}.subtle{font-size:12px;color:#9ca9c4;line-height:1.7}.metric{padding:15px 17px;border-radius:15px;border:1px solid var(--line);background:rgba(255,255,255,.025)}.metric b{display:block;font:700 25px 'Space Grotesk';color:#f6f7ff;margin-top:6px}.metric span{font:10px 'DM Mono';letter-spacing:1px;color:#8e9bb7;text-transform:uppercase}
div.stButton>button,div.stDownloadButton>button{border-radius:999px;border:1px solid rgba(85,239,208,.42);background:linear-gradient(100deg,#167c78,#4b4c9c);color:#fff;font-weight:700;min-height:44px;padding:0 22px}div.stButton>button:hover,div.stDownloadButton>button:hover{border-color:var(--teal);color:#fff;transform:translateY(-1px)}
.stTextInput input,.stTextArea textarea,.stSelectbox div[data-baseweb="select"]{background:#0d1830!important;border:1px solid rgba(157,178,218,.2)!important;color:#eef3ff!important;border-radius:12px!important}.stTextArea label,.stTextInput label,.stSelectbox label,.stFileUploader label{color:#c9d4ec!important}.stFileUploader{border:1px dashed rgba(85,239,208,.32);border-radius:15px;padding:10px;background:rgba(14,24,44,.55)}
[data-testid="stDataFrame"]{border:1px solid var(--line);border-radius:14px;overflow:hidden}.stAlert{border-radius:14px}.footer{border-top:1px solid var(--line);margin-top:50px;padding-top:20px;color:#7785a2;font:10px 'DM Mono';letter-spacing:.5px;line-height:1.8}
@media(max-width:800px){.block-container{padding:1rem 1rem 3rem}.hero-wrap{min-height:520px;padding:34px 25px;align-items:flex-start}.hero-orbit{width:100%;height:55%;right:-5%;top:42%;opacity:.75}.hero h1{letter-spacing:-2.5px}.topline{display:block}.topline div[role="radiogroup"]{justify-content:flex-start;margin-top:12px}}
@media(prefers-reduced-motion:reduce){*,*:before,*:after{animation:none!important;transition:none!important}}
</style>
""", unsafe_allow_html=True)

# ---------- Shared helpers ----------
def molecule_3d(smiles, height=440, background="#0b1429"):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        st.error("Invalid SMILES structure.")
        return
    mol_h = Chem.AddHs(mol)
    if AllChem.EmbedMolecule(mol_h, randomSeed=17) != 0:
        st.warning("Could not generate a 3D conformer for this structure.")
        return
    try: AllChem.MMFFOptimizeMolecule(mol_h, maxIters=250)
    except Exception: pass
    block = json.dumps(Chem.MolToMolBlock(mol_h))
    html = f'''<div id="pg3d" style="height:{height}px;width:100%;border-radius:18px;overflow:hidden;background:radial-gradient(circle at 50% 45%,#172d49,{background} 68%);border:1px solid rgba(120,210,207,.16)"></div>
    <script src="https://3dmol.org/build/3Dmol-min.js"></script><script>
    (function(){{const el=document.getElementById('pg3d');const mol={block};if(!window.$3Dmol){{el.innerHTML='<div style="padding:22px;color:#aab7d2;font:13px Arial">3Dmol.js could not load. Check browser internet access.</div>';return;}}const v=$3Dmol.createViewer(el,{{backgroundColor:'{background}',antialias:true}});v.addModel(mol,'mol');v.setStyle({{}},{{stick:{{radius:.17,colorscheme:'Jmol'}},sphere:{{scale:.22,colorscheme:'Jmol'}}}});v.zoomTo();v.zoom(1.05);v.render();}})();</script>'''
    st.components.v1.html(html, height=height+8, scrolling=False)

def section(title, desc, kicker="THE DISCOVERY PLATFORM"):
    st.markdown(f"<div class='section-kicker'>{kicker}</div><h2 class='section-heading'>{title}</h2><p class='section-desc'>{desc}</p>", unsafe_allow_html=True)

def metric(label, value, note=""):
    st.markdown(f"<div class='metric'><span>{label}</span><b>{value}</b><div class='subtle'>{note}</div></div>", unsafe_allow_html=True)

# ---------- Website navigation ----------
st.markdown("<div class='topline'><div class='brand'>PHARMA<span>GRAPH</span> <span style='font-size:10px;color:#9ba8c3;letter-spacing:1px'> / AI LAB</span></div>", unsafe_allow_html=True)
page = st.radio("Navigation", ["Home", "Molecule Lab", "Screening", "Docking"], horizontal=True, label_visibility="collapsed")
st.markdown("</div>", unsafe_allow_html=True)

if page == "Home":
    st.markdown("""
    <div class="hero-wrap"><div class="hero-copy"><div class="eyebrow">NEXT-GENERATION COMPUTATIONAL CHEMISTRY</div>
    <h1>Designing the<br>future of <em>medicine.</em></h1>
    <p>Where molecular science meets graph intelligence. Explore chemical space, predict molecular behaviour and prioritise promising structures through an AI-powered discovery workflow.</p>
    <div class="pillrow"><span class="pill">GRAPH NEURAL NETWORKS</span><span class="pill">GENERATIVE CHEMISTRY</span><span class="pill">VIRTUAL SCREENING</span></div>
    <div class="cta-note">✦ &nbsp; EXPLORE MOLECULAR SPACE &nbsp; · &nbsp; INTERACTIVE 3D LAB</div></div>
    <div class="hero-orbit"><div class="orbital"></div><div class="orbital two"></div><div class="orbital three"></div><div class="core"></div><i class="node n1"></i><i class="node n2"></i><i class="node n3"></i><i class="node n4"></i></div></div>
    """, unsafe_allow_html=True)
    section("A new dimension in drug discovery", "An integrated research environment connecting molecular representation, machine learning, candidate design and structure-based screening.")
    cols=st.columns(3,gap="medium")
    cards=[("01 / REPRESENT","Molecular intelligence","Transform SMILES into molecular graphs and rich chemical representations ready for machine learning."),("02 / PREDICT","Graph-based learning","Explore GCN, GraphSAGE and GIN architectures alongside classical molecular fingerprint baselines."),("03 / PRIORITISE","Virtual screening","Combine drug-likeness filters and docking scores to organise candidates for deeper investigation.")]
    for col,(num,title,desc) in zip(cols,cards):
        with col: st.markdown(f"<div class='feature'><div class='feature-no'>{num}</div><h3>{title}</h3><p>{desc}</p></div>",unsafe_allow_html=True)
    section("Molecules, in three dimensions", "Explore a real molecular conformer in an interactive 3D viewport. Drag to rotate and scroll to zoom.","INSIDE THE MOLECULE LAB")
    left,right=st.columns([1.05,.95],gap="large")
    with left:
        molecule_3d("CC(=O)Oc1ccccc1C(=O)O",390)
    with right:
        st.markdown("<div class='glass' style='height:100%'><div class='micro'>FEATURED STRUCTURE / ASPIRIN</div><h2 style='font:600 30px Space Grotesk;color:#f4f6ff;margin:14px 0 8px'>Acetylsalicylic acid</h2><p class='subtle'>A familiar small molecule shown here as an example of the 3D structure exploration workflow. The conformer is generated from its SMILES representation using RDKit.</p><div style='height:16px'></div><div class='micro'>MOLECULAR WORKFLOW</div><p class='subtle'>SMILES → molecular graph → 3D conformer → descriptors → model-assisted prioritisation</p><div style='height:20px'></div><div class='pillrow'><span class='pill'>RDKit</span><span class='pill'>3Dmol.js</span><span class='pill'>GNN READY</span></div></div>",unsafe_allow_html=True)
    section("Built as a connected research pipeline", "Move from raw molecular structures to interpretable computational evidence, with each stage designed to support the next.","THE PHARMAGRAPH APPROACH")
    stages=[("01","Curate","Molecular data and structure validation"),("02","Represent","Graph features and fingerprints"),("03","Learn","Property prediction and model comparison"),("04","Design","Generative chemistry and optimisation"),("05","Screen","Drug-likeness and docking analysis")]
    st.markdown("<div style='display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:10px'>"+"".join([f"<div class='feature' style='min-height:125px;padding:15px'><div class='feature-no'>{n}</div><h3 style='margin:12px 0 5px'>{t}</h3><p>{d}</p></div>" for n,t,d in stages])+"</div>",unsafe_allow_html=True)

elif page == "Molecule Lab":
    section("Molecule Lab", "Bring a molecular structure into the lab. Generate a conformer, inspect its geometry and calculate foundational molecular descriptors.","INTERACTIVE STRUCTURE EXPLORER")
    a,b=st.columns([.78,1.22],gap="large")
    with a:
        st.markdown("<div class='glass'><div class='micro'>01 / INPUT STRUCTURE</div><h3 style='font:600 21px Space Grotesk'>Define your molecule</h3><p class='subtle'>Paste a valid SMILES string or start with an example.</p></div>",unsafe_allow_html=True)
        sample=st.selectbox("Example structures",["Aspirin","Caffeine","Ethanol","Ibuprofen"])
        examples={"Aspirin":"CC(=O)Oc1ccccc1C(=O)O","Caffeine":"Cn1c(=O)c2c(ncn2C)n(C)c1=O","Ethanol":"CCO","Ibuprofen":"CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)O"}
        smiles=st.text_area("SMILES",examples[sample],height=110)
        if st.button("Generate 3D structure",use_container_width=True): st.session_state["pg_smiles"]=smiles.strip()
        active=st.session_state.get("pg_smiles",smiles.strip())
        mol=Chem.MolFromSmiles(active) if active else None
        if mol:
            x,y=st.columns(2)
            with x: metric("Molecular weight",f"{Descriptors.MolWt(mol):.2f}","g/mol")
            with y: metric("Calculated LogP",f"{Descriptors.MolLogP(mol):.2f}","Lipophilicity estimate")
            x,y=st.columns(2)
            with x: metric("QED",f"{QED.qed(mol):.3f}","Drug-likeness estimate")
            with y: metric("H-bond donors",str(Descriptors.NumHDonors(mol)),"Hydrogen bond donors")
        elif active: st.error("The supplied SMILES could not be parsed.")
    with b:
        st.markdown("<div class='micro'>02 / SPATIAL VIEWPORT</div><h3 style='font:600 21px Space Grotesk;color:#f3f5ff'>Interactive molecular form</h3><p class='subtle'>Rotate · zoom · inspect the generated 3D conformer</p>",unsafe_allow_html=True)
        molecule_3d(st.session_state.get("pg_smiles",examples[sample]),520)
        st.markdown("<div class='subtle'>3D conformer generation is computational. A single conformer does not represent the full flexibility or biological environment of a molecule.</div>",unsafe_allow_html=True)

elif page == "Screening":
    section("Candidate screening", "Evaluate a molecular library with structure validity checks and drug-likeness triage. Upload a CSV containing a `smiles` column.","MOLECULAR CANDIDATE TRIAGE")
    st.markdown("<div class='glass'><div class='micro'>LIBRARY INGESTION</div><h3 style='font:600 21px Space Grotesk'>Bring your candidate set</h3><p class='subtle'>The screening workflow evaluates molecular descriptors and structural alerts. It is an early computational filter, not a clinical assessment.</p></div>",unsafe_allow_html=True)
    uploaded=st.file_uploader("Candidate library · CSV",type=["csv"])
    if uploaded:
        df=pd.read_csv(uploaded)
        if "smiles" not in df.columns: st.error("The CSV must contain a column named 'smiles'.")
        else:
            st.caption(f"{len(df):,} molecular records loaded")
            if st.button("Run candidate screening",use_container_width=True):
                with st.spinner("Evaluating molecular structures and filters…"):
                    st.session_state["screen_result"]=filter_dataframe(df)
                    st.session_state["screen_total"]=len(df)
            if "screen_result" in st.session_state:
                result=st.session_state["screen_result"]; total=st.session_state["screen_total"]
                c1,c2,c3=st.columns(3)
                with c1: metric("Input structures",f"{total:,}")
                with c2: metric("Passed filters",f"{len(result):,}")
                with c3: metric("Pass rate",f"{100*len(result)/max(total,1):.1f}%")
                st.dataframe(result,use_container_width=True)
                st.download_button("Download screened candidates",result.to_csv(index=False),"pharmagraph_screened_candidates.csv","text/csv")
    else: st.info("Upload a CSV file to begin molecular screening.")

elif page == "Docking":
    section("Docking intelligence", "Review AutoDock Vina output, rank ligand poses and inspect relative predicted binding scores from your prepared docking runs.","STRUCTURE-BASED VIRTUAL SCREENING")
    st.markdown("<div class='glass'><div class='micro'>DOCKING RESULT INGESTION</div><h3 style='font:600 21px Space Grotesk'>Explore predicted binding scores</h3><p class='subtle'>Upload the docking_results.csv generated by your Vina workflow. Lower (more negative) scores are commonly treated as more favourable within the same protocol, but are not experimental binding measurements.</p></div>",unsafe_allow_html=True)
    dock=st.file_uploader("Vina results · CSV",type=["csv"])
    if dock:
        d=pd.read_csv(dock)
        if "best_affinity_kcal_mol" not in d: st.error("Expected column 'best_affinity_kcal_mol' was not found.")
        else:
            d=d.sort_values("best_affinity_kcal_mol",ascending=True,na_position="last"); valid=d.dropna(subset=["best_affinity_kcal_mol"])
            a,b,c=st.columns(3)
            with a: metric("Docked ligands",str(len(d)))
            with b: metric("Successful runs",str(len(valid)))
            with c: metric("Best score",f"{valid.best_affinity_kcal_mol.min():.2f}" if len(valid) else "—","kcal/mol")
            st.dataframe(d,use_container_width=True)
            if len(valid): st.bar_chart(valid.set_index("ligand")["best_affinity_kcal_mol"])
            st.download_button("Download ranked results",d.to_csv(index=False),"pharmagraph_ranked_docking.csv","text/csv")
    else: st.info("Upload your docking results to view ranked ligands.")

st.markdown("<div class='footer'>PHARMAGRAPH AI · GRAPH-BASED MOLECULAR DISCOVERY<br>COMPUTATIONAL RESEARCH PROTOTYPE · MODEL PREDICTIONS AND DOCKING SCORES DO NOT ESTABLISH SAFETY, EFFICACY OR CLINICAL SUITABILITY.</div>",unsafe_allow_html=True)
