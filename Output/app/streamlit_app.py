from pathlib import Path
from io import BytesIO
import json
import re
import joblib
import duckdb
import pandas as pd
import requests
import sqlglot
from sqlglot import exp
from sklearn.metrics.pairwise import cosine_similarity
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DB_PATH = PROJECT_ROOT / "Output" / "database" / "ecommerce.duckdb"
SCHEMA_CATALOG_PATH = PROJECT_ROOT / "Output" / "schema" / "schema_catalog.csv"
RETRIEVER_PATH = PROJECT_ROOT / "Output" / "schema" / "schema_retriever.joblib"
OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "qwen2.5-coder:7b"
MAX_RESULT_ROWS = 200
MAX_UPLOAD_BYTES = 50 * 1024 * 1024
MAX_UPLOAD_ROWS = 250_000
MAX_UPLOAD_TABLES = 20
SEMANTIC_TABLES = ["semantic_sales_items", "semantic_orders", "semantic_product_category_sales", "semantic_monthly_sales"]
SQL_RESERVED_WORDS = {
    "all", "alter", "and", "as", "by", "case", "create", "delete", "distinct",
    "drop", "else", "end", "from", "full", "group", "having", "in", "inner",
    "insert", "into", "join", "left", "limit", "not", "null", "on", "or",
    "order", "outer", "right", "select", "set", "then", "union", "update",
    "values", "when", "where", "with",
}

@st.cache_resource
def load_assets():
    schema_catalog = pd.read_csv(SCHEMA_CATALOG_PATH)
    retriever_bundle = joblib.load(RETRIEVER_PATH)
    schema_catalog["table_name_lower"] = schema_catalog["table_name"].str.lower()
    schema_catalog["column_name_lower"] = schema_catalog["column_name"].str.lower()
    allowed_tables = set(schema_catalog["table_name_lower"])
    schema_map = {
        table: set(group["column_name_lower"])
        for table, group in schema_catalog.groupby("table_name_lower")
    }
    schema_display = {
        table: group[["column_name", "dtype", "examples"]].to_dict("records")
        for table, group in schema_catalog.groupby("table_name_lower", sort=True)
    }
    table_descriptions = {
        table: group["semantic_description"].dropna().iloc[0] if "semantic_description" in group and not group["semantic_description"].dropna().empty else ""
        for table, group in schema_catalog.groupby("table_name_lower", sort=True)
    }
    return schema_catalog, retriever_bundle, allowed_tables, schema_map, schema_display, table_descriptions

def safe_identifier(value, fallback="column"):
    identifier = re.sub(r"[^a-zA-Z0-9_]+", "_", str(value).strip().lower())
    identifier = re.sub(r"_+", "_", identifier).strip("_") or fallback
    if identifier[0].isdigit():
        identifier = f"{fallback}_{identifier}"
    if identifier in SQL_RESERVED_WORDS:
        identifier = f"{fallback}_{identifier}"
    return identifier

def make_unique_names(values, fallback="column"):
    used = set()
    names = []
    for value in values:
        base = safe_identifier(value, fallback=fallback)
        candidate = base
        suffix = 2
        while candidate in used:
            candidate = f"{base}_{suffix}"
            suffix += 1
        used.add(candidate)
        names.append(candidate)
    return names

def prepare_uploaded_dataframe(df):
    if df is None or len(df.columns) == 0:
        raise ValueError("The uploaded table has no columns.")
    if len(df) > MAX_UPLOAD_ROWS:
        raise ValueError(f"Uploaded tables are limited to {MAX_UPLOAD_ROWS:,} rows.")
    prepared = df.copy()
    original_columns = [str(col) for col in prepared.columns]
    prepared.columns = make_unique_names(original_columns)
    prepared = prepared.dropna(how="all").reset_index(drop=True)
    column_mapping = list(zip(original_columns, prepared.columns))
    return prepared, column_mapping

def read_csv_bytes(file_bytes):
    errors = []
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return pd.read_csv(BytesIO(file_bytes), encoding=encoding)
        except (UnicodeDecodeError, pd.errors.ParserError) as exc:
            errors.append(str(exc))
    try:
        return pd.read_csv(BytesIO(file_bytes), sep=None, engine="python")
    except Exception as exc:
        errors.append(str(exc))
        raise ValueError("Could not parse the CSV file. " + errors[-1]) from exc

@st.cache_data(show_spinner=False)
def parse_uploaded_file(file_bytes, filename):
    if len(file_bytes) > MAX_UPLOAD_BYTES:
        raise ValueError(f"{filename} is larger than the 50 MB upload limit.")

    suffix = Path(filename).suffix.lower()
    file_stem = safe_identifier(Path(filename).stem, fallback="file")
    raw_tables = {}

    if suffix == ".csv":
        raw_tables[f"uploaded_{file_stem}"] = (read_csv_bytes(file_bytes), None)
    elif suffix == ".xlsx":
        try:
            sheets = pd.read_excel(BytesIO(file_bytes), sheet_name=None, engine="openpyxl")
        except ImportError as exc:
            raise ValueError("Excel .xlsx support requires: py -m pip install openpyxl") from exc
        for sheet_name, df in sheets.items():
            table_name = f"uploaded_{file_stem}_{safe_identifier(sheet_name, fallback='sheet')}"
            raw_tables[table_name] = (df, sheet_name)
    elif suffix == ".xls":
        try:
            sheets = pd.read_excel(BytesIO(file_bytes), sheet_name=None, engine="xlrd")
        except ImportError as exc:
            raise ValueError("Excel .xls support requires: py -m pip install xlrd") from exc
        for sheet_name, df in sheets.items():
            table_name = f"uploaded_{file_stem}_{safe_identifier(sheet_name, fallback='sheet')}"
            raw_tables[table_name] = (df, sheet_name)
    else:
        raise ValueError("Only CSV, XLSX, and XLS files are supported.")

    parsed = {}
    for table_name, (df, sheet_name) in raw_tables.items():
        prepared, column_mapping = prepare_uploaded_dataframe(df)
        parsed[table_name] = {
            "dataframe": prepared,
            "source_name": filename,
            "sheet_name": sheet_name,
            "column_mapping": column_mapping,
        }
    return parsed

def collect_uploaded_tables(uploaded_files):
    collected = {}
    errors = []
    for uploaded_file in uploaded_files or []:
        try:
            parsed = parse_uploaded_file(uploaded_file.getvalue(), uploaded_file.name)
            for original_name, table_info in parsed.items():
                table_name = original_name
                suffix = 2
                while table_name in collected:
                    table_name = f"{original_name}_{suffix}"
                    suffix += 1
                collected[table_name] = table_info
        except Exception as exc:
            errors.append(f"{uploaded_file.name}: {exc}")
    if len(collected) > MAX_UPLOAD_TABLES:
        errors.append(f"Only the first {MAX_UPLOAD_TABLES} uploaded tables were loaded.")
        collected = dict(list(collected.items())[:MAX_UPLOAD_TABLES])
    return collected, errors

def build_uploaded_schema(uploaded_tables):
    schema_map = {}
    schema_display = {}
    table_descriptions = {}
    rows = []

    for table_name, table_info in uploaded_tables.items():
        df = table_info["dataframe"]
        schema_map[table_name] = {str(col).lower() for col in df.columns}
        schema_display[table_name] = []
        source_label = table_info["source_name"]
        if table_info["sheet_name"]:
            source_label += f", sheet {table_info['sheet_name']}"
        table_descriptions[table_name] = (
            f"User-uploaded data from {source_label}. "
            f"Grain: one row from the uploaded table. Rows: {len(df):,}."
        )

        for col in df.columns:
            examples = ", ".join(
                str(value)[:60]
                for value in df[col].dropna().drop_duplicates().head(3).tolist()
            )
            dtype = str(df[col].dtype)
            schema_display[table_name].append(
                {"column_name": col, "dtype": dtype, "examples": examples}
            )
            rows.append(
                {
                    "table_name": table_name,
                    "column_name": col,
                    "dtype": dtype,
                    "examples": examples,
                    "semantic_description": table_descriptions[table_name],
                    "source": "uploaded",
                }
            )

    catalog = pd.DataFrame(rows)
    return catalog, set(schema_map), schema_map, schema_display, table_descriptions

def retrieve_schema_tables(question, bundle, allowed_tables, top_k=5):
    query_vector = bundle["vectorizer"].transform([question])
    scores = cosine_similarity(query_vector, bundle["matrix"]).ravel()
    ranked = scores.argsort()[::-1]
    selected = []
    for table_name in SEMANTIC_TABLES:
        if table_name in allowed_tables and table_name not in selected:
            selected.append(table_name)
    for idx in ranked:
        table_name = bundle["documents"][idx]["table_name"].lower()
        if table_name not in selected:
            selected.append(table_name)
        if len(selected) >= top_k + len(SEMANTIC_TABLES):
            break
    return selected

def format_exact_schema(table_names, schema_display, table_descriptions):
    blocks = []
    for table_name in table_names:
        if table_name not in schema_display:
            continue
        lines = [f"TABLE {table_name}: {table_descriptions.get(table_name, '')}"]
        for col in schema_display[table_name]:
            examples = col.get("examples") or ""
            lines.append(f"- {table_name}.{col['column_name']} ({col['dtype']}) examples: {examples}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)

def retrieve_schema_context(question, bundle, allowed_tables, schema_display, table_descriptions, top_k=5):
    table_names = retrieve_schema_tables(question, bundle, allowed_tables, top_k=top_k)
    return format_exact_schema(table_names, schema_display, table_descriptions)

def build_query_schema(
    question,
    scope,
    retriever_bundle,
    base_allowed_tables,
    base_schema_map,
    base_schema_display,
    base_table_descriptions,
    uploaded_tables,
    top_k=5,
):
    uploaded_catalog, uploaded_allowed, uploaded_schema_map, uploaded_schema_display, uploaded_descriptions = (
        build_uploaded_schema(uploaded_tables)
    )

    selected_tables = []
    allowed_tables = set()
    schema_map = {}
    schema_display = {}
    table_descriptions = {}

    if scope in {"ecommerce", "all"}:
        selected_tables.extend(
            retrieve_schema_tables(question, retriever_bundle, base_allowed_tables, top_k=top_k)
        )
        allowed_tables.update(base_allowed_tables)
        schema_map.update(base_schema_map)
        schema_display.update(base_schema_display)
        table_descriptions.update(base_table_descriptions)

    if scope in {"uploaded", "all"}:
        selected_tables.extend(sorted(uploaded_allowed))
        allowed_tables.update(uploaded_allowed)
        schema_map.update(uploaded_schema_map)
        schema_display.update(uploaded_schema_display)
        table_descriptions.update(uploaded_descriptions)

    selected_tables = list(dict.fromkeys(selected_tables))
    if not selected_tables:
        raise ValueError("No tables are available for the selected data source.")

    schema_context = format_exact_schema(selected_tables, schema_display, table_descriptions)
    return schema_context, allowed_tables, schema_map, uploaded_catalog

def build_sql_prompt(question, schema_context):
    return f"""
You are a precise DuckDB SQL generator for a safe local data analytics agent.

Hard rules:
1. Return exactly one SQL SELECT query only. No markdown. No explanation.
2. Use only table and column names listed in the EXACT ALLOWED SCHEMA block.
3. Do not invent, translate, pluralize, or rename columns. Copy names exactly.
4. Prefer semantic_* views for e-commerce questions when they are available.
5. Use semantic_sales_items for item revenue, shipping, products, categories, sellers, customer city/state, and monthly item sales.
6. Use semantic_orders for payment value, payment type, order status, customer city/state, and monthly order-level questions.
7. Use semantic_product_category_sales for category ranking questions.
8. Use semantic_monthly_sales for monthly sales trend questions.
9. Tables starting with uploaded_ contain files supplied by the user. Use their exact normalized table and column names.
10. Join tables only when the exact schema contains a clear shared key. Do not guess joins.
11. For summary or overview questions, return compact aggregate statistics instead of detailed rows.
12. Add LIMIT 200 when returning detailed rows.
13. Never use INSERT, UPDATE, DELETE, DROP, ALTER, CREATE, COPY, ATTACH, DETACH, PRAGMA, or transaction commands.

EXACT ALLOWED SCHEMA:
{schema_context}

User question:
{question}
""".strip()

def build_intent_prompt(question, uploaded_tables):
    uploaded_summary = "None"
    if uploaded_tables:
        uploaded_summary = "\n".join(
            f"- {table_name}: columns {', '.join(map(str, info['dataframe'].columns))}"
            for table_name, info in uploaded_tables.items()
        )
    return f"""
Classify the user's request for a local data assistant.

Return exactly one JSON object with this shape:
{{"intent":"data_query|general","scope":"ecommerce|uploaded|all","presentation":"text|table|chart","reason":"short reason"}}

Rules:
1. Use intent=data_query when answering requires filtering, counting, grouping, comparing, summarizing, listing, or calculating from tabular data.
2. Use intent=general for greetings, general explanations, or requests that do not require reading data.
3. Use scope=uploaded when the question refers to an uploaded file, sheet, its columns, or "this data".
4. Use scope=ecommerce for sales, orders, products, customers, payments, shipping, and the built-in database.
5. Use scope=all only when the user explicitly asks to combine uploaded data with the e-commerce database.
6. If uploaded tables exist and the question is ambiguous about the source, prefer uploaded.
7. Use presentation=text for summaries, explanations, direct facts, totals, averages, and questions such as "Summarize the uploaded data".
8. Use presentation=table when the user asks to list records, rows, details, or a table.
9. Use presentation=chart when the user asks for a chart, visualization, trend, distribution, or visual comparison.
10. Do not choose chart for a general summary unless the user asks for a visual or the question is specifically about a trend or comparison.

Available uploaded tables:
{uploaded_summary}

User request:
{question}
""".strip()

def infer_presentation(question):
    normalized = question.lower()
    chart_markers = [
        "chart", "graph", "plot", "visualize", "visualise", "trend", "distribution",
        "comparison", "compare", "رسم", "تشارت", "جراف", "مخطط", "ترند", "مقارنة", "قارن",
    ]
    table_markers = [
        "table", "rows", "records", "list", "details",
        "جدول", "صفوف", "سجلات", "قائمة", "تفاصيل",
    ]
    if any(marker in normalized for marker in chart_markers):
        return "chart"
    if any(marker in normalized for marker in table_markers):
        return "table"
    return "text"

def parse_json_object(text):
    cleaned = text.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", cleaned, flags=re.IGNORECASE | re.DOTALL)
    if fenced:
        cleaned = fenced.group(1).strip()
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if not match:
        raise ValueError("The model did not return a JSON object.")
    return json.loads(match.group(0))

def classify_question(question, uploaded_tables):
    try:
        decision = parse_json_object(call_ollama(build_intent_prompt(question, uploaded_tables)))
        intent = str(decision.get("intent", "")).lower()
        scope = str(decision.get("scope", "")).lower()
        presentation = str(decision.get("presentation", "")).lower()
        if intent not in {"data_query", "general"}:
            raise ValueError("Invalid intent.")
        if scope not in {"ecommerce", "uploaded", "all"}:
            raise ValueError("Invalid scope.")
        if presentation not in {"text", "table", "chart"}:
            presentation = infer_presentation(question)
        if scope == "uploaded" and not uploaded_tables:
            scope = "ecommerce"
        return {
            "intent": intent,
            "scope": scope,
            "presentation": presentation,
            "reason": str(decision.get("reason", "")).strip(),
        }
    except Exception:
        normalized = question.lower()
        general_markers = ["hello", "hi ", "what can you do", "who are you", "مرحبا", "السلام عليكم", "انت مين"]
        intent = "general" if any(marker in normalized for marker in general_markers) else "data_query"
        scope = "uploaded" if uploaded_tables else "ecommerce"
        return {
            "intent": intent,
            "scope": scope,
            "presentation": infer_presentation(question),
            "reason": "Fallback routing was used.",
        }

def answer_general_question(question):
    prompt = f"""
You are a concise local data assistant. Answer the user directly in the same language they used.
Do not claim that you queried or inspected data. Do not generate SQL because this request does not require a data query.
Mention that you can analyze the built-in e-commerce database or uploaded CSV/Excel tables when relevant.

User request:
{question}
""".strip()
    return call_ollama(prompt)

def answer_from_query_result(question, result_df):
    result_json = result_df.head(50).to_json(orient="records", date_format="iso")
    prompt = f"""
Answer the user's data question using only the SQL result below.

Rules:
1. Answer in the same language as the user.
2. Give a concise, clear text answer. Use short bullet points when useful.
3. Do not invent values or conclusions that are not supported by the result.
4. Do not include SQL or mention internal implementation details.
5. If the result is empty, say that no matching data was found.
6. The SQL result may be limited to 50 displayed records; mention this only if it affects the answer.

User question:
{question}

SQL result rows:
{result_json}
""".strip()
    return call_ollama(prompt)

def build_repair_prompt(question, schema_context, bad_sql, error_message):
    return f"""
The previous SQL query failed validation or execution. Repair it using only the exact schema below.

Repair rules:
1. Return exactly one corrected DuckDB SELECT query only.
2. Keep the user's intent.
3. Fix every invalid table or column name using the EXACT ALLOWED SCHEMA.
4. Do not reuse any table or column that is not listed.
5. Prefer semantic_* views.

Validation or execution error:
{error_message}

Invalid SQL:
{bad_sql}

EXACT ALLOWED SCHEMA:
{schema_context}

User question:
{question}
""".strip()

def call_ollama(prompt, model=OLLAMA_MODEL):
    payload = {"model": model, "prompt": prompt, "stream": False, "options": {"temperature": 0.0}}
    response = requests.post(OLLAMA_URL, json=payload, timeout=120)
    response.raise_for_status()
    return response.json().get("response", "").strip()

def extract_sql(text):
    text = text.strip()
    fence = chr(96) * 3
    pattern = fence + r"(?:sql)?\s*(.*?)" + fence
    fenced = re.search(pattern, text, flags=re.IGNORECASE | re.DOTALL)
    if fenced:
        text = fenced.group(1).strip()
    return text.strip().rstrip(";")

FORBIDDEN_NAMES = ["Insert", "Update", "Delete", "Drop", "Alter", "Create", "Command", "Transaction", "Commit", "Rollback", "Copy", "Pragma", "Attach", "Detach", "Merge", "Truncate", "Grant", "Revoke"]
FORBIDDEN_EXPRESSIONS = tuple(getattr(exp, name) for name in FORBIDDEN_NAMES if hasattr(exp, name))

def statement_context(statement):
    cte_names = {cte.alias.lower() for cte in statement.find_all(exp.CTE) if cte.alias}
    referenced_tables = set()
    table_aliases = {}
    for table in statement.find_all(exp.Table):
        table_name = table.name.lower()
        if table_name in cte_names:
            continue
        referenced_tables.add(table_name)
        alias = table.alias_or_name.lower()
        table_aliases[alias] = table_name
        table_aliases[table_name] = table_name
    projection_aliases = {
        projection.alias.lower()
        for select in statement.find_all(exp.Select)
        for projection in select.expressions
        if projection.alias
    }
    return cte_names, referenced_tables, table_aliases, projection_aliases

def validate_sql(sql, allowed_tables, schema_map):
    statements = sqlglot.parse(sql, read="duckdb")
    if len(statements) != 1:
        raise ValueError("Only one SQL statement is allowed.")
    statement = statements[0]
    if not isinstance(statement, (exp.Select, exp.Subquery, exp.Union)):
        raise ValueError("Only SELECT queries are allowed.")
    if FORBIDDEN_EXPRESSIONS and list(statement.find_all(*FORBIDDEN_EXPRESSIONS)):
        raise ValueError("Forbidden SQL operation detected.")

    cte_names, referenced_tables, table_aliases, projection_aliases = statement_context(statement)
    unknown_tables = referenced_tables - allowed_tables - cte_names
    if unknown_tables:
        raise ValueError(f"Unknown table(s): {sorted(unknown_tables)}")

    visible_columns = set()
    for table_name in referenced_tables:
        visible_columns.update(schema_map.get(table_name, set()))

    invalid_columns = []
    for column in statement.find_all(exp.Column):
        column_name = column.name.lower()
        qualifier = (column.table or "").lower()
        if column_name == "*":
            continue
        if qualifier:
            if qualifier in table_aliases:
                source_table = table_aliases[qualifier]
                if column_name not in schema_map.get(source_table, set()):
                    invalid_columns.append(f"{qualifier}.{column_name}")
            elif qualifier in cte_names:
                continue
            else:
                invalid_columns.append(f"{qualifier}.{column_name}")
        elif column_name not in visible_columns and column_name not in projection_aliases:
            invalid_columns.append(column_name)

    if invalid_columns:
        valid_hint = {table: sorted(schema_map[table]) for table in sorted(referenced_tables) if table in schema_map}
        raise ValueError(f"Unknown column(s): {sorted(set(invalid_columns))}. Valid columns by table: {valid_hint}")
    return sql.strip().rstrip(";")

def execute_read_only(sql, allowed_tables, schema_map, uploaded_tables=None):
    safe_sql = validate_sql(sql, allowed_tables, schema_map)
    limited_sql = f"SELECT * FROM ({safe_sql}) AS safe_query LIMIT {MAX_RESULT_ROWS}"
    con = duckdb.connect(str(DB_PATH), read_only=True)
    try:
        for table_name, table_info in (uploaded_tables or {}).items():
            if table_name in allowed_tables:
                con.register(table_name, table_info["dataframe"])
        return con.execute(limited_sql).fetchdf()
    finally:
        con.close()

def humanize_label(value):
    return str(value).replace("_", " ").strip().title()

def format_magnitude(value):
    if pd.isna(value):
        return "0"
    abs_value = abs(float(value))
    if abs_value >= 1_000_000_000:
        return f"{value / 1_000_000_000:.2f}B"
    if abs_value >= 1_000_000:
        return f"{value / 1_000_000:.2f}M"
    if abs_value >= 1_000:
        return f"{value / 1_000:.2f}K"
    if abs_value == int(abs_value):
        return f"{value:,.0f}"
    return f"{value:,.2f}"

def infer_time_columns(df):
    time_cols = []
    for col in df.columns:
        name = col.lower()
        if any(token in name for token in ["date", "time", "month", "year"]):
            converted = pd.to_datetime(df[col], errors="coerce")
            if converted.notna().mean() >= 0.6:
                time_cols.append(col)
    return time_cols

def prepare_chart_data(df):
    chart_df = df.copy()
    for col in infer_time_columns(chart_df):
        chart_df[col] = pd.to_datetime(chart_df[col], errors="coerce")
    numeric_cols = chart_df.select_dtypes(include="number").columns.tolist()
    time_cols = infer_time_columns(chart_df)
    category_cols = [
        col for col in chart_df.columns
        if col not in numeric_cols and col not in time_cols
    ]
    return chart_df, numeric_cols, category_cols, time_cols

def apply_chart_layout(fig, title, x_title=None, y_title=None):
    fig.update_layout(
        title={"text": title, "x": 0.02, "xanchor": "left"},
        height=520,
        margin=dict(l=40, r=30, t=85, b=60),
        template="plotly_white",
        legend_title_text="Series",
        hovermode="closest",
        font=dict(size=13),
    )
    if x_title:
        fig.update_xaxes(title_text=x_title, showgrid=True, gridcolor="rgba(0,0,0,0.08)")
    if y_title:
        fig.update_yaxes(title_text=y_title, showgrid=True, gridcolor="rgba(0,0,0,0.08)")
    return fig

def render_magnitude_cards(df):
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    cards = [
        ("Rows", len(df)),
        ("Columns", len(df.columns)),
    ]
    for col in numeric_cols[:2]:
        cards.append((f"Total {humanize_label(col)}", df[col].sum()))
    if not numeric_cols and not df.empty:
        cards.append(("Unique Values", df.iloc[:, 0].nunique()))

    cols = st.columns(min(len(cards), 4))
    for idx, (label, value) in enumerate(cards[:4]):
        cols[idx].metric(label, format_magnitude(value) if isinstance(value, (int, float)) else value)

def build_chart_options(df, title):
    chart_df, numeric_cols, category_cols, time_cols = prepare_chart_data(df)
    charts = []
    if chart_df.empty or len(chart_df.columns) < 2:
        return charts

    primary_numeric = numeric_cols[0] if numeric_cols else None
    secondary_numeric = numeric_cols[1] if len(numeric_cols) > 1 else None
    primary_category = category_cols[0] if category_cols else None
    primary_time = time_cols[0] if time_cols else None

    if primary_category and primary_numeric:
        ranked = chart_df[[primary_category, primary_numeric]].dropna().head(30)
        vertical = px.bar(
            ranked,
            x=primary_category,
            y=primary_numeric,
            text=primary_numeric,
            labels={primary_category: humanize_label(primary_category), primary_numeric: humanize_label(primary_numeric)},
            title=f"{title} - Bar Comparison",
        )
        vertical.update_traces(texttemplate="%{text:.3s}", textposition="outside", marker_color="#2563eb")
        charts.append(("Bar", apply_chart_layout(vertical, f"{title} - Bar Comparison", humanize_label(primary_category), humanize_label(primary_numeric))))

        horizontal = px.bar(
            ranked.sort_values(primary_numeric, ascending=True).tail(20),
            x=primary_numeric,
            y=primary_category,
            orientation="h",
            text=primary_numeric,
            labels={primary_category: humanize_label(primary_category), primary_numeric: humanize_label(primary_numeric)},
            title=f"{title} - Ranked Comparison",
        )
        horizontal.update_traces(texttemplate="%{text:.3s}", textposition="outside", marker_color="#059669")
        charts.append(("Ranked Bar", apply_chart_layout(horizontal, f"{title} - Ranked Comparison", humanize_label(primary_numeric), humanize_label(primary_category))))

    if primary_time and primary_numeric:
        trend = chart_df[[primary_time, primary_numeric]].dropna().sort_values(primary_time)
        line = px.line(
            trend,
            x=primary_time,
            y=primary_numeric,
            markers=True,
            labels={primary_time: humanize_label(primary_time), primary_numeric: humanize_label(primary_numeric)},
            title=f"{title} - Trend Over Time",
        )
        line.update_traces(line=dict(width=3, color="#7c3aed"))
        charts.append(("Trend", apply_chart_layout(line, f"{title} - Trend Over Time", humanize_label(primary_time), humanize_label(primary_numeric))))

    if primary_category and primary_numeric:
        top_share = chart_df[[primary_category, primary_numeric]].dropna().head(12)
        donut = px.pie(
            top_share,
            names=primary_category,
            values=primary_numeric,
            hole=0.45,
            title=f"{title} - Share Breakdown",
        )
        donut.update_traces(textposition="inside", textinfo="percent+label")
        charts.append(("Share", apply_chart_layout(donut, f"{title} - Share Breakdown")))

        treemap = px.treemap(
            top_share,
            path=[primary_category],
            values=primary_numeric,
            title=f"{title} - Magnitude Map",
        )
        charts.append(("Magnitude Map", apply_chart_layout(treemap, f"{title} - Magnitude Map")))

    if primary_numeric and secondary_numeric:
        scatter_df = chart_df.dropna(subset=[primary_numeric, secondary_numeric]).head(200)
        scatter = px.scatter(
            scatter_df,
            x=primary_numeric,
            y=secondary_numeric,
            color=primary_category if primary_category else None,
            size=primary_numeric if primary_numeric else None,
            hover_name=primary_category if primary_category else None,
            labels={primary_numeric: humanize_label(primary_numeric), secondary_numeric: humanize_label(secondary_numeric)},
            title=f"{title} - Numeric Comparison",
        )
        charts.append(("Scatter", apply_chart_layout(scatter, f"{title} - Numeric Comparison", humanize_label(primary_numeric), humanize_label(secondary_numeric))))

    return charts

def render_visualizations(df, question):
    render_magnitude_cards(df)
    charts = build_chart_options(df, question)
    if not charts:
        st.info("No suitable chart was detected for this result.")
        return
    tabs = st.tabs([name for name, _ in charts])
    for tab, (name, fig) in zip(tabs, charts):
        with tab:
            st.plotly_chart(fig, width="stretch")

def answer_question(
    question,
    scope,
    retriever_bundle,
    base_allowed_tables,
    base_schema_map,
    base_schema_display,
    base_table_descriptions,
    uploaded_tables,
    top_k=5,
    max_repair_attempts=2,
):
    schema_context, allowed_tables, schema_map, _ = build_query_schema(
        question=question,
        scope=scope,
        retriever_bundle=retriever_bundle,
        base_allowed_tables=base_allowed_tables,
        base_schema_map=base_schema_map,
        base_schema_display=base_schema_display,
        base_table_descriptions=base_table_descriptions,
        uploaded_tables=uploaded_tables,
        top_k=top_k,
    )
    prompt = build_sql_prompt(question, schema_context)
    repair_history = []
    for attempt in range(max_repair_attempts + 1):
        raw_response = call_ollama(prompt)
        sql = extract_sql(raw_response)
        try:
            df = execute_read_only(sql, allowed_tables, schema_map, uploaded_tables=uploaded_tables)
            return sql, df, attempt, repair_history
        except Exception as exc:
            repair_history.append({"attempt": attempt, "sql": sql, "error": str(exc)})
            if attempt >= max_repair_attempts:
                raise
            prompt = build_repair_prompt(question, schema_context, sql, str(exc))

st.set_page_config(page_title="Safe Local NL-to-SQL Agent", layout="wide")
st.title("Safe Local NL-to-SQL Agent")
st.caption("Local Ollama + CSV/Excel uploads + DuckDB + exact schema prompting + AST validation + auto-repair")

if not DB_PATH.exists() or not RETRIEVER_PATH.exists():
    st.error("Run the notebooks first: 01_Data_To_DuckDB and 02_Schema_Retrieval.")
    st.stop()

schema_catalog, retriever_bundle, base_allowed_tables, base_schema_map, base_schema_display, base_table_descriptions = load_assets()

st.sidebar.header("Data Sources")
uploaded_files = st.sidebar.file_uploader(
    "Upload CSV or Excel files",
    type=["csv", "xlsx", "xls"],
    accept_multiple_files=True,
    help="Files stay in the current Streamlit session and are queried in memory.",
)
uploaded_tables, upload_errors = collect_uploaded_tables(uploaded_files)
for error in upload_errors:
    st.sidebar.error(error)

if uploaded_tables:
    st.sidebar.success(f"{len(uploaded_tables)} table(s) ready")
    for table_name, table_info in uploaded_tables.items():
        df = table_info["dataframe"]
        st.sidebar.caption(f"{table_name}: {len(df):,} rows x {len(df.columns)} columns")
else:
    st.sidebar.caption("Built-in e-commerce database is active.")

routing_mode = st.sidebar.selectbox(
    "Question Routing",
    ["Auto (model decides)", "E-commerce database", "Uploaded files", "All data sources"],
    help="Auto lets the local model decide whether a query is needed and which data source to use.",
)

default_question = "Summarize the uploaded data" if uploaded_tables else "Show total revenue by month"
question = st.text_input("Ask a question about your data", default_question)

with st.expander("Available Schema"):
    schema_tabs = st.tabs(["E-commerce", "Uploaded Files"])
    with schema_tabs[0]:
        st.dataframe(
            schema_catalog.drop(columns=["table_name_lower", "column_name_lower"], errors="ignore"),
            width="stretch",
        )
    with schema_tabs[1]:
        uploaded_catalog, _, _, _, _ = build_uploaded_schema(uploaded_tables)
        if uploaded_catalog.empty:
            st.info("Upload a CSV or Excel file to inspect its normalized schema.")
        else:
            st.dataframe(uploaded_catalog, width="stretch")
            preview_table = st.selectbox(
                "Preview uploaded table",
                list(uploaded_tables),
                key="uploaded_preview_table",
            )
            st.dataframe(uploaded_tables[preview_table]["dataframe"].head(20), width="stretch")
            with st.expander("Column name mapping"):
                for table_name, table_info in uploaded_tables.items():
                    st.write(f"**{table_name}**")
                    mapping_df = pd.DataFrame(
                        table_info["column_mapping"],
                        columns=["Original column", "SQL column"],
                    )
                    st.dataframe(mapping_df, width="stretch", hide_index=True)

if st.button("Generate and run SQL", type="primary") and question.strip():
    try:
        if routing_mode == "Auto (model decides)":
            route = classify_question(question, uploaded_tables)
        else:
            scope_map = {
                "E-commerce database": "ecommerce",
                "Uploaded files": "uploaded",
                "All data sources": "all",
            }
            presentation_route = classify_question(question, uploaded_tables)
            route = {
                "intent": "data_query",
                "scope": scope_map[routing_mode],
                "presentation": presentation_route["presentation"],
                "reason": "The data source was selected manually.",
            }

        st.caption(
            f"Routing: {humanize_label(route['intent'])} | "
            f"Source: {humanize_label(route['scope'])} | "
            f"Output: {humanize_label(route['presentation'])} | {route['reason']}"
        )

        if route["intent"] == "general":
            st.subheader("Answer")
            st.write(answer_general_question(question))
            st.stop()
        if route["scope"] in {"uploaded", "all"} and not uploaded_tables:
            raise ValueError("Upload at least one CSV or Excel file for this data source.")

        sql, result_df, repair_attempts, repair_history = answer_question(
            question=question,
            scope=route["scope"],
            retriever_bundle=retriever_bundle,
            base_allowed_tables=base_allowed_tables,
            base_schema_map=base_schema_map,
            base_schema_display=base_schema_display,
            base_table_descriptions=base_table_descriptions,
            uploaded_tables=uploaded_tables,
        )
        st.subheader("Generated SQL")
        st.code(sql, language="sql")
        st.caption(f"Repair attempts used: {repair_attempts}")
        if repair_history:
            with st.expander("Repair history"):
                st.json(repair_history)

        if route["presentation"] == "text":
            st.subheader("Answer")
            st.write(answer_from_query_result(question, result_df))
            with st.expander("Query Result"):
                st.dataframe(result_df, width="stretch")
        elif route["presentation"] == "table":
            st.subheader("Result")
            st.dataframe(result_df, width="stretch")
        else:
            st.subheader("Visual Analysis")
            render_visualizations(result_df, question)
            with st.expander("Query Result"):
                st.dataframe(result_df, width="stretch")
    except Exception as exc:
        st.error(str(exc))
