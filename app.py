import os
import io
import json
import time
import hashlib
import sqlite3
import requests
import fitz  # PyMuPDF
import pandas as pd
import plotly.express as px
import streamlit as st
import streamlit.components.v1 as components
from typing import List, Optional
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

# ==========================================
# 1. PAGE CONFIG & HIGH-CONTRAST POLISHED UI
# ==========================================
st.set_page_config(
    page_title="EnzyMine Search | Enzyme Kinetics Literature Engine",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
    .stApp {
        background-color: #f8fafc !important;
        color: #0f172a !important;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    /* Force readable high-contrast buttons across mobile dark/light modes */
    div.stButton > button {
        background-color: #1d4ed8 !important;
        color: #ffffff !important;
        border: none !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        padding: 0.45rem 1rem !important;
        box-shadow: 0 2px 6px rgba(29, 78, 216, 0.25) !important;
    }
    div.stButton > button:hover {
        background-color: #1e40af !important;
        color: #ffffff !important;
    }
    /* Top Header Banner */
    .top-nav {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%);
        padding: 1.3rem 1.6rem;
        border-radius: 14px;
        margin-bottom: 1.1rem;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.14);
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
    }
    .top-nav h1 {
        color: #ffffff !important;
        font-size: 1.65rem;
        font-weight: 700;
        margin: 0;
    }
    .top-nav p {
        color: #cbd5e1 !important;
        font-size: 0.86rem;
        margin: 0.25rem 0 0 0;
    }
    .nav-pills {
        display: flex;
        gap: 8px;
        margin-top: 8px;
        flex-wrap: wrap;
    }
    .nav-pill {
        background: rgba(255, 255, 255, 0.14);
        color: #e0f2fe !important;
        padding: 4px 11px;
        border-radius: 20px;
        font-size: 0.76rem;
        font-weight: 600;
        border: 1px solid rgba(255, 255, 255, 0.22);
    }
    /* Search Result Cards */
    .g-card {
        background-color: #ffffff;
        border: 1px solid #cbd5e1;
        border-radius: 12px;
        padding: 1rem 1.2rem 0.7rem 1.2rem;
        margin-top: 0.65rem;
        box-shadow: 0 2px 5px rgba(15, 23, 42, 0.04);
    }
    .g-meta {
        font-size: 0.8rem;
        color: #475569;
        margin-bottom: 0.25rem;
    }
    .g-title-link {
        font-size: 1.08rem;
        font-weight: 700;
        color: #1d4ed8 !important;
        text-decoration: none;
        display: block;
        margin-bottom: 0.35rem;
        line-height: 1.35;
    }
    .g-title-link:hover {
        text-decoration: underline;
    }
    .g-abstract {
        font-size: 0.86rem;
        color: #334155;
        line-height: 1.48;
        margin-bottom: 0.3rem;
    }
    .tag-oa {
        background-color: #dcfce7;
        color: #166534;
        padding: 2px 9px;
        border-radius: 12px;
        font-size: 0.73rem;
        font-weight: 700;
    }
    .tag-pub {
        background-color: #f1f5f9;
        color: #475569;
        padding: 2px 9px;
        border-radius: 12px;
        font-size: 0.73rem;
        font-weight: 600;
    }
    .tag-src {
        background-color: #eff6ff;
        color: #1e40af;
        padding: 2px 8px;
        border-radius: 12px;
        font-size: 0.72rem;
        font-weight: 600;
    }
    /* In-App Reader Panel */
    .reader-panel {
        background-color: #ffffff;
        border: 2px solid #1d4ed8;
        border-radius: 12px;
        padding: 1.2rem 1.4rem;
        margin: 0.8rem 0 1.4rem 0;
        box-shadow: 0 10px 28px rgba(29, 78, 216, 0.15);
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# 2. LOCAL SQLITE DATABASE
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
    df = pd.read_sql_query("SELECT * FROM kinetics_data ORDER BY year DESC, id DESC", conn)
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
# 3. PYDANTIC EXTRACTION SCHEMA
# ==========================================
class KineticRecord(BaseModel):
    year: Optional[int] = Field(None, description="Publication year (1913-2026)")
    doi_or_pmid: Optional[str] = Field(None, description="DOI or PubMed ID")
    enzyme_name: str = Field(..., description="Enzyme name, e.g., Strictosidine beta-glucosidase")
    ec_number: Optional[str] = Field("3.2.1.105", description="EC number if mentioned")
    organism: str = Field(..., description="Source organism, e.g., Catharanthus roseus or Vinca rosea")
    variant_type: str = Field(..., description="Wild-type or Mutant")
    mutation_details: Optional[str] = Field(None, description="Point mutation e.g. E207Q, or None")
    substrate: str = Field(..., description="Substrate name e.g. Strictosidine, pNPG")
    km_value: Optional[float] = Field(None, description="Numerical Km value")
    km_unit: Optional[str] = Field(None, description="Exact unit e.g. uM, mM, M")
    kcat_value: Optional[float] = Field(None, description="Numerical kcat value")
    kcat_unit: Optional[str] = Field(None, description="Exact unit e.g. s-1, min-1")
    vmax_value: Optional[float] = Field(None, description="Numerical Vmax value")
    vmax_unit: Optional[str] = Field(None, description="Exact unit e.g. U/mg, nmol/min/mg")
    ph: Optional[float] = Field(None, description="Assay pH")
    temperature_c: Optional[float] = Field(None, description="Assay temperature in Celsius")
    assay_notes: Optional[str] = Field(None, description="Buffer, cofactors, or assay conditions")
    confidence: str = Field(..., description="High, Medium, or Low")

class ExtractionBatch(BaseModel):
    records: List[KineticRecord]

# ==========================================
# 4. HELPER FUNCTIONS
# ==========================================
def standardize_units_and_flag(rec: dict) -> dict:
    flags = []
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
            flags.append("Verify Km unit")
        if km_std is not None and (km_std < 0.001 or km_std > 500000):
            flags.append("Unusual Km magnitude")

    kcat = rec.get("kcat_value")
    kcat_u = (rec.get("kcat_unit") or "").strip().lower()
    kcat_std = None
    if kcat is not None:
        if any(x in kcat_u for x in ["s-1", "s^-1", "/s", "sec"]):
            kcat_std = kcat
        elif any(x in kcat_u for x in ["min-1", "min^-1", "/min"]):
            kcat_std = kcat / 60.0
        else:
            flags.append("Verify kcat unit")

    rec["km_standardized_uM"] = round(km_std, 4) if km_std is not None else None
    rec["kcat_standardized_s1"] = round(kcat_std, 4) if kcat_std is not None else None
    rec["unit_flag"] = "; ".join(flags) if flags else "OK"
    return rec

@st.cache_data(ttl=86400)
def lookup_pubchem_cid(substrate_name: str) -> str:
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

def fetch_pdf_smart(pdf_url: str, doi: str) -> Optional[bytes]:
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/122.0.0.0 Safari/537.36",
        "Accept": "application/pdf,*/*"
    }
    urls_to_try = []
    if pdf_url and str(pdf_url).startswith("http"):
        urls_to_try.append(str(pdf_url).strip())

    if doi and str(doi).strip():
        try:
            up_url = f"https://api.unpaywall.org/v2/{requests.utils.quote(str(doi).strip())}?email=research@enzymine.org"
            ur = requests.get(up_url, timeout=8)
            if ur.status_code == 200:
                best_oa = ur.json().get("best_oa_location") or {}
                alt_pdf = best_oa.get("url_for_pdf")
                if alt_pdf and alt_pdf not in urls_to_try:
                    urls_to_try.append(alt_pdf)
        except Exception:
            pass

    for target_url in urls_to_try:
        try:
            r = requests.get(target_url, headers=headers, timeout=18, allow_redirects=True)
            if r.status_code == 200 and (b"%PDF" in r.content[:25] or "pdf" in r.headers.get("Content-Type", "").lower()):
                return r.content
        except Exception:
            continue
    return None

def extract_from_pdf_bytes(pdf_bytes: bytes, filename: str, use_vision_fallback: bool = True) -> List[dict]:
    client = get_gemini_client()
    if not client:
        st.error("GEMINI_API_KEY is missing. Please add it to Streamlit Secrets.")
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
            pix = page.get_pixmap(dpi=150)
            page_images.append(types.Part.from_bytes(data=pix.tobytes("png"), mime_type="image/png"))

    full_text = "\n".join(extracted_text)

    prompt = """
    You are an expert enzymologist and biochemical data curator (EnzyExtract pipeline).
    Extract ALL enzyme kinetic parameters (Km, kcat, Vmax, pH, Temperature) from the provided scientific paper.
    Pay strict attention to:
    1. Distinguishing micro-molar (µM / uM) from milli-molar (mM) — never confuse 'µ' with 'm'.
    2. Distinguishing s^-1 from min^-1.
    3. Capturing historical organism synonyms (e.g., Vinca rosea for Catharanthus roseus).
    4. Separating Wild-type and Mutant enzyme entries if reported in tables or text.
    If no numeric kinetic constants are present, return an empty list.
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

def reconstruct_abstract(inverted_index: dict) -> str:
    if not inverted_index or not isinstance(inverted_index, dict):
        return ""
    word_positions = []
    for word, positions in inverted_index.items():
        for pos in positions:
            word_positions.append((pos, word))
    word_positions.sort()
    return " ".join([w for _, w in word_positions])

def search_literature_full_span(query_text: str, start_year: int, end_year: int) -> pd.DataFrame:
    headers = {"User-Agent": "EnzyMineSearch/3.2 (mailto:research@enzymine.org)"}
    records = []

    raw_terms = [t.strip() for t in query_text.split(",") if t.strip()]
    if not raw_terms:
        raw_terms = ["Strictosidine glucosidase"]

    for q in raw_terms:
        # 1. OpenAlex
        try:
            oa_url = "https://api.openalex.org/works"
            params = {
                "search": q,
                "filter": f"from_publication_date:{start_year}-01-01,to_publication_date:{end_year}-12-31",
                "per-page": 200
            }
            r = requests.get(oa_url, params=params, headers=headers, timeout=18)
            if r.status_code == 200:
                for item in r.json().get("results", []):
                    doi = (item.get("doi") or "").replace("https://doi.org/", "")
                    best_loc = item.get("best_oa_location") or {}
                    oa_info = item.get("open_access") or {}
                    abstract_txt = reconstruct_abstract(item.get("abstract_inverted_index"))
                    records.append({
                        "Year": item.get("publication_year"),
                        "Title": item.get("title"),
                        "Journal": ((item.get("primary_location") or {}).get("source") or {}).get("display_name") or "Scientific Journal",
                        "DOI": doi,
                        "DOI_Link": f"https://doi.org/{doi}" if doi else "",
                        "Open_Access": oa_info.get("is_oa", False),
                        "PDF_URL": best_loc.get("pdf_url") or oa_info.get("oa_url") or "",
                        "Abstract": abstract_txt,
                        "Source": "OpenAlex",
                        "Matched_Query": q
                    })
        except Exception:
            pass

        # 2. Europe PMC
        try:
            epmc_url = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
            params = {
                "query": f'({q}) AND (FIRST_PDATE:[{start_year} TO {end_year}])',
                "resultType": "core",
                "pageSize": 200,
                "format": "json"
            }
            r = requests.get(epmc_url, params=params, headers=headers, timeout=18)
            if r.status_code == 200:
                for item in r.json().get("resultList", {}).get("result", []):
                    pdf_url = ""
                    for u in (item.get("fullTextUrlList") or {}).get("fullTextUrl", []):
                        if u.get("documentStyle") == "pdf" and u.get("availabilityCode") == "OA":
                            pdf_url = u.get("url", "")
                            break
                    yr = item.get("pubYear")
                    doi = item.get("doi") or ""
                    records.append({
                        "Year": int(yr) if str(yr).isdigit() else None,
                        "Title": item.get("title"),
                        "Journal": item.get("journalTitle") or "Europe PMC",
                        "DOI": doi,
                        "DOI_Link": f"https://doi.org/{doi}" if doi else f"https://europepmc.org/article/{item.get('source', 'MED')}/{item.get('id', '')}",
                        "Open_Access": item.get("isOpenAccess") == "Y",
                        "PDF_URL": pdf_url,
                        "Abstract": item.get("abstractText") or "",
                        "Source": "EuropePMC",
                        "Matched_Query": q
                    })
        except Exception:
            pass

    if not records:
        return pd.DataFrame()

    df = pd.DataFrame(records)
    df["DOI_clean"] = df["DOI"].fillna("").str.lower().str.strip()
    df["Title_clean"] = df["Title"].fillna("").str.lower().str.replace(r"[^a-z0-9]", "", regex=True)
    
    df_with_doi = df[df["DOI_clean"] != ""].drop_duplicates(subset=["DOI_clean"])
    df_no_doi = df[df["DOI_clean"] == ""].drop_duplicates(subset=["Title_clean"])
    df_final = pd.concat([df_with_doi, df_no_doi], ignore_index=True).drop(columns=["DOI_clean", "Title_clean"])
    
    return df_final.sort_values(by="Year", ascending=False, na_position="last").reset_index(drop=True)

# ==========================================
# 5. POLISHED HEADER & NAVIGATION
# ==========================================
df_master = load_all_kinetics()
unique_papers_count = df_master["source_file"].nunique() if not df_master.empty else 0

st.markdown('<div id="top-anchor"></div>', unsafe_allow_html=True)
st.markdown(f"""
<div class="top-nav">
    <div>
        <h1>🧬 EnzyMine Search</h1>
        <p>Scientific Literature Engine (1913–2026) • In-App Document Reader • Automated Kinetics Extraction</p>
    </div>
    <div class="nav-pills">
        <span class="nav-pill">📊 {len(df_master)} Kinetic Entries</span>
        <span class="nav-pill">📄 {unique_papers_count} Papers Curated</span>
        <span class="nav-pill">🔗 UniProt & PubChem Synced</span>
    </div>
</div>
""", unsafe_allow_html=True)

tab_search, tab_upload, tab_db, tab_charts, tab_copilot = st.tabs([
    "🔍 Search & Read Literature",
    "📄 Upload & Extract PDFs",
    f"📊 Kinetics Database ({len(df_master)})",
    "📈 Analytics & Trends",
    "🤖 AI Literature Co-Pilot"
])

# ==========================================
# TAB 1: GOOGLE-STYLE SEARCH + MOBILE-PROOF READER
# ==========================================
with tab_search:
    s_col1, s_col2 = st.columns([4.5, 1])
    with s_col1:
        search_query = st.text_input(
            "Search literature",
            value="Strictosidine glucosidase, Strictosidine beta-glucosidase, Catharanthus roseus strictosidine, 3.2.1.105",
            placeholder="Search enzyme name, EC number, organism, or keyword...",
            label_visibility="collapsed"
        )
    with s_col2:
        search_btn = st.button("🔍 Search", type="primary", use_container_width=True)

    f1, f2, f3, f4 = st.columns([2.2, 1.3, 1.1, 0.9])
    with f1:
        yr_range = st.slider("Year Range", 1913, 2026, (1913, 2026), label_visibility="collapsed")
    with f2:
        sort_order = st.selectbox("Sort Order", ["Newest First (2026 → 1913)", "Oldest First (1913 → 2026)"], label_visibility="collapsed")
    with f3:
        oa_only = st.checkbox("Open-Access PDFs Only", value=False)
    with f4:
        results_per_page = st.selectbox("Results per page", [15, 30, 50, 100], index=0, label_visibility="collapsed")

    if search_btn or "search_df" not in st.session_state:
        with st.spinner("Searching OpenAlex & Europe PMC archives (1913–2026)..."):
            df_res = search_literature_full_span(search_query, yr_range[0], yr_range[1])
            st.session_state["search_df"] = df_res
            st.session_state["page_num"] = 1

    # ==========================================
    # IN-APP READER PANEL (AUTO-SCROLLS TO TOP WHEN OPENED)
    # ==========================================
    if st.session_state.get("reader_paper") is not None:
        rp = st.session_state["reader_paper"]
        
        # Auto-scroll smoothly to top so mobile user immediately sees the opened reader
        if st.session_state.get("scroll_to_reader", False):
            components.html(
                "<script>window.parent.document.getElementById('top-anchor').scrollIntoView({behavior: 'smooth'});</script>",
                height=0
            )
            st.session_state["scroll_to_reader"] = False

        st.markdown('<div class="reader-panel">', unsafe_allow_html=True)
        
        r_head1, r_head2 = st.columns([5, 1])
        with r_head1:
            st.markdown(f"### 📖 {rp.get('Title', 'Publication Viewer')}")
            st.caption(f"Year: {rp.get('Year') or 'N/A'}  •  Journal: {rp.get('Journal') or 'N/A'}  •  DOI: {rp.get('DOI') or 'N/A'}")
        with r_head2:
            if st.button("✖ Close Reader", key="close_reader_btn", use_container_width=True):
                st.session_state["reader_paper"] = None
                st.session_state["reader_pdf_bytes"] = None
                st.rerun()

        act_c1, act_c2, act_c3 = st.columns(3)
        with act_c1:
            if rp.get("DOI_Link"):
                st.link_button("🌐 Open Publisher Page", rp["DOI_Link"], use_container_width=True)
        with act_c2:
            scholar_q = f"https://scholar.google.com/scholar?q={requests.utils.quote(str(rp.get('Title', '')))}"
            st.link_button("🎓 Find on Google Scholar", scholar_q, use_container_width=True)
        with act_c3:
            if st.session_state.get("reader_pdf_bytes"):
                st.download_button(
                    "⬇️ Download PDF",
                    data=st.session_state["reader_pdf_bytes"],
                    file_name=f"{rp.get('Year', 'paper')}.pdf",
                    mime="application/pdf",
                    use_container_width=True
                )

        if rp.get("Abstract"):
            st.markdown("**Abstract**")
            st.write(rp["Abstract"])

        # Load PDF inside reader if not already loaded
        if st.session_state.get("reader_pdf_bytes") is None and st.session_state.get("reader_pdf_attempted") != rp.get("Title"):
            st.session_state["reader_pdf_attempted"] = rp.get("Title")
            with st.spinner("Checking and loading full-text PDF inside app..."):
                st.session_state["reader_pdf_bytes"] = fetch_pdf_smart(rp.get("PDF_URL", ""), rp.get("DOI", ""))

        if st.session_state.get("reader_pdf_bytes"):
            pdf_bytes = st.session_state["reader_pdf_bytes"]
            doc = fitz.open(stream=pdf_bytes, filetype="pdf")
            
            st.divider()
            if st.button("🧬 Extract Kinetic Parameters (Km, kcat, Vmax) From This Document", key="extract_from_reader_btn", use_container_width=True):
                with st.spinner("Extracting enzyme kinetic parameters via Gemini AI..."):
                    fname = f"{rp.get('Year', 'doc')}_{rp.get('DOI') or 'paper'}.pdf".replace("/", "_")
                    extracted = extract_from_pdf_bytes(pdf_bytes, fname)
                    if extracted:
                        save_kinetics_rows(extracted)
                        st.success(f"Extracted and saved {len(extracted)} kinetic records to the database!")
                        st.dataframe(pd.DataFrame(extracted), use_container_width=True)
                    else:
                        st.warning("No numeric Km, kcat, or Vmax constants were detected in this PDF.")

            st.markdown(f"**Full Document Viewer ({len(doc)} Pages)**")
            pg = st.slider("Select Page Number", 1, len(doc), 1, key="pdf_reader_slider")
            pix = doc[pg - 1].get_pixmap(dpi=150)
            st.image(pix.tobytes("png"), caption=f"Page {pg} of {len(doc)}", use_container_width=True)
        else:
            st.info("Direct PDF streaming was restricted by the publisher host. Use 'Open Publisher Page' or 'Find on Google Scholar' above to download the PDF, then upload it in the 'Upload & Extract PDFs' tab.")
        
        st.markdown('</div>', unsafe_allow_html=True)

    # ==========================================
    # SEARCH RESULTS LIST (MOBILE-FRIENDLY FULL CARDS)
    # ==========================================
    df_search = st.session_state.get("search_df", pd.DataFrame())
    if not df_search.empty:
        df_view = df_search.copy()
        df_view = df_view[(df_view["Year"].isna()) | ((df_view["Year"] >= yr_range[0]) & (df_view["Year"] <= yr_range[1]))]
        if oa_only:
            df_view = df_view[df_view["Open_Access"] == True]
        
        ascending_flag = True if "Oldest" in sort_order else False
        df_view = df_view.sort_values(by="Year", ascending=ascending_flag, na_position="last").reset_index(drop=True)

        min_y = int(df_view["Year"].dropna().min()) if df_view["Year"].notna().any() else yr_range[0]
        max_y = int(df_view["Year"].dropna().max()) if df_view["Year"].notna().any() else yr_range[1]
        st.caption(f"Showing {len(df_view)} results ({min_y} – {max_y})  •  {int(df_view['Open_Access'].sum())} Open-Access files available")

        total_pages = max(1, (len(df_view) - 1) // results_per_page + 1)
        curr_page = st.session_state.get("page_num", 1)
        if curr_page > total_pages:
            curr_page = 1

        start_idx = (curr_page - 1) * results_per_page
        end_idx = start_idx + results_per_page
        page_slice = df_view.iloc[start_idx:end_idx]

        for row_num, row in page_slice.iterrows():
            link_url = row["PDF_URL"] if str(row["PDF_URL"]).startswith("http") else (row["DOI_Link"] or "#")
            badge_html = '<span class="tag-oa">Open Access</span>' if row["Open_Access"] else '<span class="tag-pub">Publisher Link</span>'
            src_html = f'<span class="tag-src">{row["Source"]}</span>'
            snippet = (str(row["Abstract"])[:260] + "...") if row["Abstract"] else f"Published in {row['Journal']} ({row['Year']}). Tap 'Read & Extract Inside App' below to view abstract and document."

            uid_seed = f"{curr_page}_{row_num}_{row['DOI']}_{row['Title']}"
            btn_key = "read_btn_" + hashlib.md5(uid_seed.encode("utf-8")).hexdigest()[:14]

            st.markdown(f"""
            <div class="g-card">
                <div class="g-meta">{row['Journal']} • <b>{row['Year'] or 'N/A'}</b> • DOI: {row['DOI'] or 'N/A'} &nbsp;{badge_html} {src_html}</div>
                <a class="g-title-link" href="{link_url}" target="_blank">{row['Title']}</a>
                <div class="g-abstract">{snippet}</div>
            </div>
            """, unsafe_allow_html=True)

            # High-contrast readable button directly below each card (works cleanly on mobile & desktop)
            if st.button("📖 Read & Extract Inside App", key=btn_key, use_container_width=True):
                st.session_state["reader_paper"] = row.to_dict()
                st.session_state["reader_pdf_bytes"] = None
                st.session_state["reader_pdf_attempted"] = None
                st.session_state["scroll_to_reader"] = True
                st.rerun()

        st.write("")
        p_col1, p_col2, p_col3 = st.columns([1, 2, 1])
        with p_col1:
            if curr_page > 1 and st.button("⬅️ Previous Page", use_container_width=True):
                st.session_state["page_num"] = curr_page - 1
                st.rerun()
        with p_col2:
            st.markdown(f"<p style='text-align:center; color:#475569; font-weight:600; margin-top:8px;'>Page {curr_page} of {total_pages}</p>", unsafe_allow_html=True)
        with p_col3:
            if curr_page < total_pages and st.button("Next Page ➡️", use_container_width=True):
                st.session_state["page_num"] = curr_page + 1
                st.rerun()
    else:
        st.info("No publications found for this query. Try broadening your search keywords.")

# ==========================================
# TAB 2: UPLOAD PDF FILES
# ==========================================
with tab_upload:
    st.subheader("Upload Research Paper PDFs")
    st.caption("Extracts Km, kcat, Vmax, pH, and Temperature from digital text, tables, and scanned historical pages (1913–1995) with UniProt & PubChem alignment.")
    
    vision_mode = st.checkbox("Enable Vision OCR for Scanned Historical PDFs (1913–1995)", value=True)
    uploaded_files = st.file_uploader("Select one or more PDF files", type=["pdf"], accept_multiple_files=True)

    if uploaded_files and st.button("🧬 Extract Kinetics Data", use_container_width=True):
        prog_bar = st.progress(0)
        all_new_rows = []
        for idx, up_file in enumerate(uploaded_files):
            with st.spinner(f"Processing {up_file.name}..."):
                pdf_bytes = up_file.read()
                rows = extract_from_pdf_bytes(pdf_bytes, up_file.name, use_vision_fallback=vision_mode)
                save_kinetics_rows(rows)
                all_new_rows.extend(rows)
            prog_bar.progress((idx + 1) / len(uploaded_files))

        if all_new_rows:
            st.success(f"Extracted {len(all_new_rows)} kinetic records and saved them to the database.")
            st.dataframe(pd.DataFrame(all_new_rows), use_container_width=True)
            time.sleep(1)
            st.rerun()
        else:
            st.warning("No numeric kinetic constants (Km, kcat, Vmax) were found in the uploaded files.")

# ==========================================
# TAB 3: MASTER KINETICS DATABASE
# ==========================================
with tab_db:
    st.subheader("Extracted Enzyme Kinetics Database")
    if df_master.empty:
        st.info("The database is currently empty. Open a paper in Search or upload a PDF to extract kinetic constants.")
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

        exp1, exp2 = st.columns(2)
        with exp1:
            csv_data = df_filtered.to_csv(index=False).encode("utf-8")
            st.download_button("⬇️ Download CSV", data=csv_data, file_name="Enzyme_Kinetics_Master.csv", mime="text/csv", use_container_width=True)
        with exp2:
            excel_buffer = io.BytesIO()
            with pd.ExcelWriter(excel_buffer, engine="openpyxl") as writer:
                df_filtered.to_excel(writer, index=False, sheet_name="Kinetics_Data")
            st.download_button("⬇️ Download Excel (.xlsx)", data=excel_buffer.getvalue(), file_name="Enzyme_Kinetics_Master.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", use_container_width=True)

# ==========================================
# TAB 4: ANALYTICS
# ==========================================
with tab_charts:
    st.subheader("Kinetic Parameter Analytics")
    if df_master.empty:
        st.info("Extract kinetic data first to view charts.")
    else:
        ch1, ch2 = st.columns(2)
        with ch1:
            km_valid = df_master.dropna(subset=["km_standardized_uM"])
            if not km_valid.empty:
                fig_km = px.scatter(
                    km_valid, x="year", y="km_standardized_uM", color="variant_type",
                    hover_data=["enzyme_name", "substrate", "organism", "ph", "temperature_c"],
                    title="Standardized Km (µM) by Publication Year",
                    template="plotly_white", log_y=True
                )
                st.plotly_chart(fig_km, use_container_width=True)
        with ch2:
            ph_valid = df_master.dropna(subset=["ph", "km_standardized_uM"])
            if not ph_valid.empty:
                fig_ph = px.scatter(
                    ph_valid, x="ph", y="km_standardized_uM", color="substrate",
                    hover_data=["enzyme_name", "organism", "variant_type"],
                    title="Assay pH vs. Standardized Km (µM)",
                    template="plotly_white", log_y=True
                )
                st.plotly_chart(fig_ph, use_container_width=True)

# ==========================================
# TAB 5: AI LITERATURE CO-PILOT
# ==========================================
with tab_copilot:
    st.subheader("AI Literature Co-Pilot")
    if df_master.empty:
        st.info("Extract at least one paper first to query your dataset.")
    else:
        user_q = st.text_input("Ask a question about your extracted kinetics data:")
        if user_q and st.button("Ask AI", use_container_width=True):
            client = get_gemini_client()
            if client:
                with st.spinner("Analyzing dataset..."):
                    data_context = df_master.to_csv(index=False)
                    prompt = f"""
                    You are a biochemistry research assistant. Answer the user's question strictly using the extracted enzyme kinetics dataset below.
                    Always cite the exact source_file, year, organism, substrate, and kinetic values.
                    
                    DATASET (CSV):
                    {data_context[:60000]}
                    
                    QUESTION:
                    {user_q}
                    """
                    resp = client.models.generate_content(
                        model="gemini-2.5-flash",
                        contents=prompt
                    )
                    st.markdown(resp.text)
