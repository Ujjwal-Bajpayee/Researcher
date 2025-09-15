import streamlit as st
import pandas as pd
import requests
import os
from dotenv import load_dotenv

# Prefer Streamlit secrets, fallback to .env
PERPLEXITY_API_KEY = st.secrets["PERPLEXITY_API_KEY"] if "PERPLEXITY_API_KEY" in st.secrets else None
if not PERPLEXITY_API_KEY:
    load_dotenv()
    PERPLEXITY_API_KEY = os.getenv("PERPLEXITY_API_KEY", "")

def generate_researchers(query, columns):
    if not PERPLEXITY_API_KEY:
        return "Perplexity API key not found. Please set PERPLEXITY_API_KEY in your .env file or Streamlit secrets."
    headers = {
        "Authorization": f"Bearer {PERPLEXITY_API_KEY}",
        "Content-Type": "application/json"
    }
    url = "https://api.perplexity.ai/chat/completions"  # Updated endpoint
    # Remove 'List of research papers in last two years' from columns if present
    columns = [col for col in columns if col.lower() != "list of research papers in last two years".lower()]
    prompt = f"""You are an expert research assistant. Based on the following user query, return a markdown table with between 40 and 100 researchers, each with an H-index above 40, with columns: {', '.join(columns)}. Query: {query}. Only return the table, no explanation. Only include real researchers; do not fabricate data or fill with examples. Do not include a column for list of research papers in last two years."""
    payload = {
        "model": "sonar-pro", 
        "messages": [
            {"role": "user", "content": prompt}
        ]
    }
    try:
        response = requests.post(url, headers=headers, json=payload, timeout=60)
        response.raise_for_status()
        data = response.json()
        return data["choices"][0]["message"]["content"]
    except Exception as e:
        return f"Error fetching data from Perplexity API: {e}"

def parse_markdown_table(md_table):
    import io
    try:
        # Remove leading/trailing whitespace and empty lines
        lines = [line.strip() for line in md_table.strip().splitlines() if line.strip()]
        # Remove markdown table border lines if present
        if len(lines) > 1 and set(lines[1].replace('|','').strip()) <= set('-:'):
            lines.pop(1)
        clean_md = '\n'.join(lines)
        df = pd.read_table(io.StringIO(clean_md), sep='|')
        df = df.loc[:, ~df.columns.str.contains('^Unnamed')]  # Remove unnamed columns
        df = df.applymap(lambda x: x.strip() if isinstance(x, str) else x)
        return df
    except Exception:
        return pd.DataFrame()

def main():
    st.title("Top Researchers/Papers Finder")
    st.write("Enter your query and get a list of top researchers/papers.")

    default_columns = [
        "Name", "Affiliation", "Country",
        "Disease area", "Hospital", "A few words about them", "H-Index", "Official Email"
    ]
    if "columns" not in st.session_state:
        st.session_state["columns"] = default_columns.copy()

    with st.form("query_form"):
        query = st.text_input("Enter your query", "I want top 20 researchers doing research in the field of asthma in Europe")
        new_col = st.text_input("Add a new column (optional)")
        submitted = st.form_submit_button("Search")
        if new_col and new_col not in st.session_state["columns"]:
            st.session_state["columns"].append(new_col)

    if submitted:
        with st.spinner("Generating results..."):
            md_table = generate_researchers(query, st.session_state["columns"])
            df = parse_markdown_table(md_table)
            if not df.empty:
                st.dataframe(df, use_container_width=True)
                csv = df.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="Download results as CSV",
                    data=csv,
                    file_name="researchers.csv",
                    mime="text/csv"
                )
            else:
                st.error("Failed to parse results. Please try again.")
                with st.expander("Show raw GPT output"):
                    st.code(md_table)

if __name__ == "__main__":
    main()
