import os
import io
import json
import time
import sqlite3
import requests
import fitz  # PyMuPDF
import pandas as pd
import plotly.express as px
import streamlit as st
from typing import List, Optional
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

# ==========================================
# 1. PAGE CONFIG & DARK-MODE SAAS STYLING
# ==========================================
st.set_page_config(
    page_title="EnzyMine AI | Strictosidine Kinetics Studio",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .stApp {
        background-color: #0b0f19;
        color: #e2e8f0;
    }
    .main-header {
        background: linear-gradient(90deg, #111827 0%, #1e293b 100%);
        padding: 1.5rem 2rem;
        border-radius: 12px;
        border: 1px solid #334155;
        margin-bottom: 1.5rem;
    }
    .main-header h1 {
        color: #38bdf8;
        margin: 0;
        font-size: 1.9rem;
    }
    .main-header p {
        color: #94a3b8;
        margin: 0.3rem 0 0 0;
        font-size: 0.95rem;
    }
    .metric-card {
        background-color: #111827;
        border: 1px solid #1f2937;
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
    }
    .metric-val {
        font-size: 1.6rem;
        font-weight: 700;
        color: #38bdf8;
    }
    .metric-lbl {
        font-size: 0.85rem;
        color: #94a3b8;
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# 2. LOCAL SQLITE DATABASE (PERSISTENT STORAGE)
# ==========================================
DB_PATH = "enzymine_kinetics.db"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS kinetics_data (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source_file TEXT,
            year INTEGER,
            doi_or_pmid TEXT,
            enzyme_name TEXT,
            ec_number TEXT,
            organism TEXT,
            variant_type TEXT,
            mutation_details TEXT,
            substrate TEXT,
            km_value REAL,
            km_unit TEXT,
            km_standardized_uM REAL,
            kcat_value REAL,
            kcat_unit TEXT,
            kcat_standardized_s1 REAL,
            vmax_value REAL,
            vmax_unit TEXT,
            ph REAL,
            temperature_c REAL,
            assay_notes TEXT,
            confidence TEXT,
            unit_flag TEXT,
            uniprot_id TEXT,
            pubchem_cid TEXT
        )
    """)
    conn.commit()
    conn.close()

init_db()

def load_all_kinetics():
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query("SELECT * FROM kinetics_data ORDER BY year ASC, id DESC", conn)
    conn.close()
    return df

def save_kinetics_rows(rows: List[dict]):
    if not rows:
        return
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    for r in rows:
        c.execute("""
            INSERT INTO kinetics_data (
                source_file, year, doi_or_pmid, enzyme_name, ec_number, organism,
                variant_type, mutation_details, substrate, km_value, km_unit,
                km_standardized_uM, kcat_value, kcat_unit, kcat_standardized_s1,
                vmax_value, vmax_unit, ph, temperature_c, assay_notes,
                confidence, unit_flag, uniprot_id, pubchem_cid
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            r.get("source_file"), r.get("year"), r.get("doi_or_pmid"),
            r.get("enzyme_name"), r.get("ec_number"), r.get("organism"),
            r.get("variant_type"), r.get("mutation_details"), r.get("substrate"),
            r.get("km_value"), r.get("km_unit"), r.get("km_standardized_uM"),
            r.get("kcat_value"), r.get("kcat_unit"), r.get("kcat_standardized_s1"),
            r.get("vmax_value"), r.get("vmax_unit"), r.get("ph"),
            r.get("temperature_c"), r.get("assay_notes"), r.get("confidence"),
            r.get("unit_flag"), r.get("uniprot_id"), r.get("pubchem_cid")
        ))
    conn.commit()
    conn.close()

# ==========================================
# 3. PYDANTIC SCHEMA FOR ENZYEXTRACT LOGIC
# ==========================================
class KineticRecord(BaseModel):
    year: Optional[int] = Field(None, description="Publication year of the paper (1913-2026)")
    doi_or_pmid: Optional[str] = Field(None, description="DOI or PubMed ID if visible")
    enzyme_name: str = Field(..., description="Enzyme name, e.g., Strictosidine beta-glucosidase")
    ec_number: Optional[str] = Field("3.2.1.105", description="EC number if mentioned")
    organism: str = Field(..., description="Source organism, e.g., Catharanthus roseus or Vinca rosea")
    variant_type: str = Field(..., description="Wild-type or Mutant")
    mutation_details: Optional[str] = Field(None, description="Specific point mutation e.g. E207Q, or None")
    substrate: str = Field(..., description="Substrate name e.g. Strictosidine, pNPG")
    km_value: Optional[float] = Field(None, description="Numerical Km value")
    km_unit: Optional[str] = Field(None, description="Exact unit from text e.g. uM, mM, M")
    kcat_value: Optional[float] = Field(None, description="Numerical kcat value")
    kcat_unit: Optional[str] = Field(None, description="Exact unit e.g. s-1, min-1")
    vmax_value: Optional[float] = Field(None, description="Numerical Vmax value")
    vmax_unit: Optional[str] = Field(None, description="Exact unit e.g. U/mg, nmol/min/mg")
    ph: Optional[float] = Field(None, description="Assay pH")
    temperature_c: Optional[float] = Field(None, description="Assay temperature in Celsius")
    assay_notes: Optional[str] = Field(None, description="Buffer, cofactors, or special assay conditions")
    confidence: str = Field(..., description="High, Medium, or Low based on clarity of values and units")

class ExtractionBatch(BaseModel):
    records: List[KineticRecord]

# ==========================================
# 4. HELPER FUNCTIONS (UNITS, APIS, GEMINI)
# ==========================================
def standardize_units_and_flag(rec: dict) -> dict:
    """EnzyExtract style unit normalization & 1000x/60x error detection."""
    flags = []
    
    # Standardize Km to uM
    km = rec.get("km_value")
    km_u = (rec.get("km_unit") or "").strip().lower()
    km_std = None
    if km is not None:
        if km_u in ["um", "µm", "μm", "micromolar"]:
            km_std = km
        elif km_u in ["mm", "millimolar"]:
            km_std = km * 1000.0
        elif km_u in ["nm", "nanomolar"]:
            km_std = km / 1000.0
        elif km_u in ["m", "molar"]:
            km_std = km * 1e6
        else:
            flags.append("Check Km unit")
            
        if km_std is not None and (km_std < 0.001 or km_std > 500000):
            flags.append("Unusual Km magnitude (check uM vs mM)")

    # Standardize kcat to s^-1
    kcat = rec.get("kcat_value")
    kcat_u = (rec.get("kcat_unit") or "").strip().lower()
    kcat_std = None
    if kcat is not None:
        if any(x in kcat_u for x in ["s-1", "s^-1", "/s", "sec"]):
            kcat_std = kcat
        elif any(x in kcat_u for x in ["min-1", "min^-1", "/min"]):
            kcat_std = kcat / 60.0
        else:
            flags.append("Check kcat unit")

    rec["km_standardized_uM"] = round(km_std, 4) if km_std is not None else None
    rec["kcat_standardized_s1"] = round(kcat_std, 4) if kcat_std is not None else None
    rec["unit_flag"] = "; ".join(flags) if flags else "OK"
    return rec

@st.cache_data(ttl=86400)
def lookup_pubchem_cid(substrate_name: str) -> str:
    """PubChem REST API se chemical CID fetch karta hai."""
    if not substrate_name:
        return ""
    try:
        url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{requests.utils.quote(substrate_name)}/cids/JSON"
        r = requests.get(url, timeout=6)
        if r.status_code == 200:
            cids = r.json().get("IdentifierList", {}).get("CID", [])
            return str(cids[0]) if cids else ""
    except Exception:
        pass
    return ""

@st.cache_data(ttl=86400)
def lookup_uniprot_id(enzyme_name: str, organism: str) -> str:
    """UniProt API se matching accession ID fetch karta hai."""
    if not enzyme_name:
        return ""
    try:
        q = f'({enzyme_name}) AND ({organism})' if organism else enzyme_name
        url = "https://rest.uniprot.org/uniprotkb/search"
        r = requests.get(url, params={"query": q, "format": "json", "size": 1}, timeout=6)
        if r.status_code == 200:
            results = r.json().get("results", [])
            if results:
                return results[0].get("primaryAccession", "")
    except Exception:
        pass
    return ""

def get_gemini_client():
    api_key = st.secrets.get("GEMINI_API_KEY") or os.environ.get("GEMINI_API_KEY")
    if not api_key:
        return None
    return genai.Client(api_key=api_key)

def extract_from_pdf_bytes(pdf_bytes: bytes, filename: str, use_vision_fallback: bool = True) -> List[dict]:
    """PDF text ya scanned pages (1913-2026) se structured kinetic data nikalta hai."""
    client = get_gemini_client()
    if not client:
        st.error("GEMINI_API_KEY missing hai! Streamlit Secrets mein key add karein.")
        return []

    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    extracted_text = []
    page_images = []

    for page_num in range(len(doc)):
        page = doc[page_num]
        txt = page.get_text("text").strip()
        if txt:
            extracted_text.append(f"--- PAGE {page_num + 1} ---\n{txt}")
        elif use_vision_fallback and page_num < 12:
            # Scanned historical PDF (1913-1995) ke liye high-res image rendering
            pix = page.get_pixmap(dpi=150)
            page_images.append(types.Part.from_bytes(data=pix.tobytes("png"), mime_type="image/png"))

    full_text = "\n".join(extracted_text)

    prompt = """
    You are an expert enzymologist and biochemical data curator (EnzyExtract pipeline).
    Extract ALL enzyme kinetic parameters (Km, kcat, Vmax, pH, Temperature) from the provided scientific paper.
    Pay special attention to:
    1. Distinguishing micro-molar (µM / uM) from milli-molar (mM) — never confuse 'µ' with 'm'.
    2. Distinguishing s^-1 from min^-1.
    3. Capturing historical organism names (e.g., Vinca rosea is a historical synonym for Catharanthus roseus).
    4. Capturing both Wild-type and Mutant enzyme entries separately if reported in tables or text.
    If no kinetic constants are present in the document, return an empty list.
    """

    contents = [prompt]
    if len(full_text) > 150:
        contents.append(full_text[:120000])
    if page_images:
        contents.extend(page_images)

    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=contents,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=ExtractionBatch,
                temperature=0.1
            )
        )
        parsed = json.loads(response.text)
        raw_records = parsed.get("records", [])
    except Exception as e:
        st.error(f"Extraction error ({filename}): {e}")
        return []

    final_rows = []
    for rec in raw_records:
        rec["source_file"] = filename
        rec = standardize_units_and_flag(rec)
        rec["pubchem_cid"] = lookup_pubchem_cid(rec.get("substrate", ""))
        rec["uniprot_id"] = lookup_uniprot_id(rec.get("enzyme_name", ""), rec.get("organism", ""))
        final_rows.append(rec)

    return final_rows

def search_historical_literature(queries: List[str], start_year: int, end_year: int) -> pd.DataFrame:
    """OpenAlex + Europe PMC se 1913-2026 tak ke papers fetch karta hai."""
    headers = {"User-Agent": "EnzyMinePhD/1.0"}
    records = []

    for q in queries:
        # OpenAlex
        try:
            oa_url = "https://api.openalex.org/works"
            params = {
                "search": q,
                "filter": f"from_publication_date:{start_year}-01-01,to_publication_date:{end_year}-12-31",
                "per-page": 50
            }
            r = requests.get(oa_url, params=params, headers=headers, timeout=15)
            if r.status_code == 200:
                for item in r.json().get("results", []):
                    doi = (item.get("doi") or "").replace("https://doi.org/", "")
                    best_loc = item.get("best_oa_location") or {}
                    oa_info = item.get("open_access") or {}
                    records.append({
                        "Year": item.get("publication_year"),
                        "Title": item.get("title"),
                        "Journal": ((item.get("primary_location") or {}).get("source") or {}).get("display_name"),
                        "DOI": doi,
                        "Open_Access": oa_info.get("is_oa", False),
                        "PDF_URL": best_loc.get("pdf_url") or oa_info.get("oa_url") or "",
                        "Source": "OpenAlex",
                        "Matched_Query": q
                    })
        except Exception:
            pass

        # Europe PMC
        try:
            epmc_url = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
            params = {
                "query": f'("{q}") AND (FIRST_PDATE:[{start_year} TO {end_year}])',
                "resultType": "core",
                "pageSize": 50,
                "format": "json"
            }
            r = requests.get(epmc_url, params=params, headers=headers, timeout=15)
            if r.status_code == 200:
                for item in r.json().get("resultList", {}).get("result", []):
                    pdf_url = ""
                    for u in (item.get("fullTextUrlList") or {}).get("fullTextUrl", []):
                        if u.get("documentStyle") == "pdf" and u.get("availabilityCode") == "OA":
                            pdf_url = u.get("url", "")
                            break
                    yr = item.get("pubYear")
                    records.append({
                        "Year": int(yr) if str(yr).isdigit() else None,
                        "Title": item.get("title"),
                        "Journal": item.get("journalTitle"),
                        "DOI": item.get("doi") or "",
                        "Open_Access": item.get("isOpenAccess") == "Y",
                        "PDF_URL": pdf_url,
                        "Source": "EuropePMC",
                        "Matched_Query": q
                    })
        except Exception:
            pass

    if not records:
        return pd.DataFrame()

    df = pd.DataFrame(records)
    df["DOI_clean"] = df["DOI"].fillna("").str.lower().str.strip()
    df_with_doi = df[df["DOI_clean"] != ""].drop_duplicates(subset=["DOI_clean"])
    df_no_doi = df[df["DOI_clean"] == ""].drop_duplicates(subset=["Title"])
    df_final = pd.concat([df_with_doi, df_no_doi], ignore_index=True).drop(columns=["DOI_clean"])
    return df_final.sort_values(by="Year", ascending=True, na_position="last").reset_index(drop=True)

# ==========================================
# 5. MAIN WEBSITE HEADER & KPI METRICS
# ==========================================
st.markdown("""
<div class="main-header">
    <h1>🧬 EnzyMine Studio — Enzyme Kinetics Literature Miner</h1>
    <p>Automated Historical & Modern Literature Mining (1913–2026) • Unit-Safe Extraction • UniProt & PubChem Alignment</p>
</div>
""", unsafe_allow_html=True)

df_master = load_all_kinetics()

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.markdown(f'<div class="metric-card"><div class="metric-val">{len(df_master)}</div><div class="metric-lbl">Total Kinetic Entries</div></div>', unsafe_allow_html=True)
with col2:
    unique_papers = df_master["source_file"].nunique() if not df_master.empty else 0
    st.markdown(f'<div class="metric-card"><div class="metric-val">{unique_papers}</div><div class="metric-lbl">Papers Processed</div></div>', unsafe_allow_html=True)
with col3:
    high_conf = len(df_master[df_master["confidence"] == "High"]) if not df_master.empty else 0
    st.markdown(f'<div class="metric-card"><div class="metric-val">{high_conf}</div><div class="metric-lbl">High-Confidence Rows</div></div>', unsafe_allow_html=True)
with col4:
    mutants = len(df_master[df_master["variant_type"].str.lower() == "mutant"]) if not df_master.empty else 0
    st.markdown(f'<div class="metric-card"><div class="metric-val">{mutants}</div><div class="metric-lbl">Mutant Variants Tracked</div></div>', unsafe_allow_html=True)

st.write("")

# ==========================================
# 6. WEBSITE NAVIGATION TABS
# ==========================================
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🔍 1. Historical Search (1913–2026)",
    "📄 2. PDF & Scanned Paper Extractor",
    "📊 3. Master Kinetics Database",
    "📈 4. Analytics & Chronology",
    "🤖 5. AI Literature Co-Pilot"
])

# ------------------------------------------
# TAB 1: HISTORICAL LITERATURE SEARCH
# ------------------------------------------
with tab1:
    st.subheader("1913 se 2026 Tak Ke Papers Khojein (OpenAlex + Europe PMC)")
    st.caption("Modern names (Strictosidine glucosidase, EC 3.2.1.105) aur purane botanical synonyms (Vinca rosea) ek saath search honge.")
    
    c1, c2 = st.columns([3, 1])
    with c1:
        default_queries = "Strictosidine glucosidase, Strictosidine beta-glucosidase, 3.2.1.105, Catharanthus roseus strictosidine, Vinca rosea glucosidase"
        query_input = st.text_area("Search Keywords & Historical Synonyms (comma-separated):", value=default_queries, height=80)
    with c2:
        yr_range = st.slider("Publication Year Range", 1913, 2026, (1913, 2026))
        run_search = st.button("🚀 Search Archives", type="primary", use_container_width=True)

    if run_search:
        q_list = [q.strip() for q in query_input.split(",") if q.strip()]
        with st.spinner("1913–2026 ke archives scan ho rahe hain..."):
            df_lit = search_historical_literature(q_list, yr_range[0], yr_range[1])
            st.session_state["lit_results"] = df_lit

    if "lit_results" in st.session_state and not st.session_state["lit_results"].empty:
        df_lit = st.session_state["lit_results"]
        st.success(f"Total {len(df_lit)} unique papers mile ({df_lit['Open_Access'].sum()} Open-Access).")
        st.dataframe(df_lit, use_container_width=True, height=380)

        # Direct Auto-Extract from Open-Access PDF Links
        oa_with_links = df_lit[df_lit["PDF_URL"].astype(str).str.startswith("http")]
        if not oa_with_links.empty:
            st.info(f"Inme se {len(oa_with_links)} papers ke direct PDF links available hain. Aap upar se links dekh kar download kar sakte hain ya niche ke button se top 5 open-access PDFs auto-extract kar sakte hain.")
            if st.button("⚡ Auto-Fetch & Extract Top 5 Open-Access PDFs"):
                progress = st.progress(0)
                total_added = 0
                subset = oa_with_links.head(5)
                for i, (_, row) in enumerate(subset.iterrows()):
                    try:
                        r = requests.get(row["PDF_URL"], timeout=20)
                        if r.status_code == 200 and b"%PDF" in r.content[:10]:
                            fname = f"{row['Year']}_{row['DOI'] or i}.pdf".replace("/", "_")
                            rows = extract_from_pdf_bytes(r.content, fname)
                            save_kinetics_rows(rows)
                            total_added += len(rows)
                    except Exception:
                        pass
                    progress.progress((i + 1) / len(subset))
                st.success(f"Auto-extraction complete! {total_added} kinetic entries database mein add hui hain.")
                st.rerun()

# ------------------------------------------
# TAB 2: PDF & SCANNED PAPER EXTRACTOR
# ------------------------------------------
with tab2:
    st.subheader("Research Paper PDFs Upload Karein (Modern Digital + 1913–1995 Scanned PDFs)")
    st.caption("Yeh module text, tables, aur purane scanned pages (Vision OCR) se Km, kcat, Vmax, pH, aur Temperature nikal kar UniProt/PubChem se align karta hai.")

    vision_mode = st.checkbox("Enable Vision OCR Fallback for Old Scanned PDFs (1913–1995)", value=True)
    uploaded_files = st.file_uploader("Ek ya multiple PDF files select karein", type=["pdf"], accept_multiple_files=True)

    if uploaded_files and st.button("🧬 Extract Kinetic Parameters", type="primary"):
        prog_bar = st.progress(0)
        all_new_rows = []
        for idx, up_file in enumerate(uploaded_files):
            with st.spinner(f"Analyzing {up_file.name}..."):
                pdf_bytes = up_file.read()
                rows = extract_from_pdf_bytes(pdf_bytes, up_file.name, use_vision_fallback=vision_mode)
                save_kinetics_rows(rows)
                all_new_rows.extend(rows)
            prog_bar.progress((idx + 1) / len(uploaded_files))

        if all_new_rows:
            st.success(f"Extraction Complete! {len(all_new_rows)} kinetic records extract hokar permanent database mein save ho gayi hain.")
            st.dataframe(pd.DataFrame(all_new_rows), use_container_width=True)
            time.sleep(1)
            st.rerun()
        else:
            st.warning("Uploaded files mein koi numeric kinetic parameter (Km/kcat/Vmax) nahi mila.")

# ------------------------------------------
# TAB 3: MASTER KINETICS DATABASE & EXPORT
# ------------------------------------------
with tab3:
    st.subheader("Master Curated Kinetics Database (EnzyExtract Format)")
    
    if df_master.empty:
        st.info("Abhi database khaali hai. Tab 1 ya Tab 2 se papers extract karein.")
    else:
        f1, f2, f3 = st.columns(3)
        with f1:
            org_filter = st.multiselect("Filter by Organism", options=df_master["organism"].dropna().unique())
        with f2:
            sub_filter = st.multiselect("Filter by Substrate", options=df_master["substrate"].dropna().unique())
        with f3:
            conf_filter = st.multiselect("Filter by Confidence", options=["High", "Medium", "Low"])

        df_filtered = df_master.copy()
        if org_filter:
            df_filtered = df_filtered[df_filtered["organism"].isin(org_filter)]
        if sub_filter:
            df_filtered = df_filtered[df_filtered["substrate"].isin(sub_filter)]
        if conf_filter:
            df_filtered = df_filtered[df_filtered["confidence"].isin(conf_filter)]

        st.dataframe(df_filtered, use_container_width=True, height=420)

        # Export Buttons (Excel & CSV)
        exp1, exp2, exp3 = st.columns([1, 1, 2])
        with exp1:
            csv_data = df_filtered.to_csv(index=False).encode("utf-8")
            st.download_button("⬇️ Download CSV", data=csv_data, file_name="Strictosidine_Kinetics_Master.csv", mime="text/csv", use_container_width=True)
        with exp2:
            excel_buffer = io.BytesIO()
            with pd.ExcelWriter(excel_buffer, engine="openpyxl") as writer:
                df_filtered.to_excel(writer, index=False, sheet_name="Kinetics_Data")
            st.download_button("⬇️ Download Excel (.xlsx)", data=excel_buffer.getvalue(), file_name="Strictosidine_Kinetics_Master.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", use_container_width=True)

# ------------------------------------------
# TAB 4: ANALYTICS & CHRONOLOGICAL TIMELINE
# ------------------------------------------
with tab4:
    st.subheader("Chronological & Kinetic Parameter Visualization (1913–2026)")
    
    if df_master.empty:
        st.info("Charts dekhne ke liye pehle kuch papers extract karein.")
    else:
        ch1, ch2 = st.columns(2)
        with ch1:
            km_valid = df_master.dropna(subset=["km_standardized_uM"])
            if not km_valid.empty:
                fig_km = px.scatter(
                    km_valid,
                    x="year",
                    y="km_standardized_uM",
                    color="variant_type",
                    hover_data=["enzyme_name", "substrate", "organism", "ph", "temperature_c"],
                    title="Standardized Km (µM) Over Publication Years",
                    template="plotly_dark",
                    log_y=True
                )
                st.plotly_chart(fig_km, use_container_width=True)
            else:
                st.caption("Km scatter plot ke liye numeric Km data chahiye.")

        with ch2:
            ph_valid = df_master.dropna(subset=["ph", "km_standardized_uM"])
            if not ph_valid.empty:
                fig_ph = px.scatter(
                    ph_valid,
                    x="ph",
                    y="km_standardized_uM",
                    color="substrate",
                    size="temperature_c" if ph_valid["temperature_c"].notna().all() else None,
                    hover_data=["enzyme_name", "organism", "variant_type"],
                    title="Assay pH vs. Standardized Km (µM)",
                    template="plotly_dark",
                    log_y=True
                )
                st.plotly_chart(fig_ph, use_container_width=True)
            else:
                st.caption("pH vs Km plot ke liye pH aur Km values chahiye.")

# ------------------------------------------
# TAB 5: AI LITERATURE CO-PILOT
# ------------------------------------------
with tab5:
    st.subheader("AI Literature Co-Pilot (Apne Extracted Dataset Se Sawal Poochein)")
    
    if df_master.empty:
        st.info("Co-Pilot use karne ke liye pehle kam se kam ek paper extract karein.")
    else:
        user_q = st.text_input("Apna PhD research sawal likhein (e.g., 'Catharanthus roseus ke wild-type aur mutants ke Km mein kya antar hai?'):")
        if user_q and st.button("Ask Co-Pilot", type="primary"):
            client = get_gemini_client()
            if client:
                with st.spinner("Database analyze ho raha hai..."):
                    data_context = df_master.to_csv(index=False)
                    prompt = f"""
                    You are a PhD biochemistry research assistant. Answer the user's question strictly using the extracted enzyme kinetics dataset below.
                    Always cite the exact source_file, year, organism, substrate, and kinetic values in your answer.
                    
                    DATASET (CSV):
                    {data_context[:60000]}
                    
                    USER QUESTION:
                    {user_q}
                    """
                    resp = client.models.generate_content(
                        model="gemini-2.5-flash",
                        contents=prompt
                    )
                    st.markdown(resp.text)
