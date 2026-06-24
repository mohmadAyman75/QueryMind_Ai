# QueryMind AI

QueryMind AI is a safe local data assistant.

It lets a user ask questions in normal language instead of writing SQL by hand.
The project can work with the included e-commerce database or with CSV and Excel
files uploaded from the Streamlit interface.

The full process runs on the local machine:

- Ollama runs the language model.
- DuckDB stores and queries the data.
- `sqlglot` checks every generated SQL query.
- Pandas reads and prepares uploaded files.
- Streamlit provides the user interface.
- Plotly creates interactive charts.

No external AI API is required.

## Main Features

- Ask data questions in simple English or Arabic.
- Use the built-in sales and e-commerce database.
- Upload one or more CSV, XLSX, or XLS files.
- Read all sheets from an Excel workbook.
- Clean table and column names for safe SQL use.
- Let the model choose the correct data source.
- Let the model choose a text answer, table, or chart.
- Send the exact relevant schema to the model.
- Use semantic views with clear business column names.
- Validate SQL by reading its Abstract Syntax Tree, or AST.
- Allow only one read-only `SELECT` statement.
- Reject unknown tables and columns.
- Repair invalid SQL automatically.
- Limit query results to a safe number of rows.
- Create several Plotly charts for comparison and trends.

## System Overview

```mermaid
flowchart LR
    User["User question"] --> UI["Streamlit app"]
    Files["CSV or Excel files"] --> UI
    DB["E-commerce DuckDB"] --> Agent["QueryMind Agent"]
    UI --> Router["Intent and output router"]
    Router --> Agent
    Agent --> Schema["Relevant exact schema"]
    Schema --> LLM["Local Qwen model through Ollama"]
    LLM --> SQL["Generated SELECT query"]
    SQL --> Guard["sqlglot AST validator"]
    Guard -->|Valid| Execute["Read-only DuckDB execution"]
    Guard -->|Invalid| Repair["Auto-repair prompt"]
    Repair --> LLM
    Execute --> Result["Query result"]
    Result --> Text["Text answer"]
    Result --> Table["Data table"]
    Result --> Chart["Plotly charts"]
```

## How a Question Moves Through the Project

The user does not need to choose every technical step. QueryMind first studies the
question, then decides what type of work is needed.

```mermaid
flowchart TD
    Q["User enters a question"] --> I{"Does the question need data?"}
    I -->|No| G["Return a normal text answer"]
    I -->|Yes| S{"Which data source?"}
    S -->|Built-in sales data| E["Use e-commerce schema"]
    S -->|Uploaded file| U["Use uploaded table schema"]
    S -->|Both| B["Use both schemas"]
    E --> P{"Best output type?"}
    U --> P
    B --> P
    P -->|Summary or explanation| T["Text answer"]
    P -->|List or records| D["Table"]
    P -->|Trend, comparison, or chart request| C["Chart"]
```

Examples:

| User question | Data source | Output |
|---|---|---|
| `Summarize the uploaded data` | Uploaded file | Text answer |
| `List the last 20 orders` | E-commerce database | Table |
| `Create a chart of revenue by month` | E-commerce database | Chart |
| `Compare sales by product in this file` | Uploaded file | Chart |
| `What can you do?` | No database query | Text answer |

## Query Pipeline

Every data question follows the same controlled pipeline.

```mermaid
sequenceDiagram
    actor User
    participant App as Streamlit
    participant Router as Intent Router
    participant Schema as Schema Retriever
    participant Ollama as Local LLM
    participant Validator as SQL Validator
    participant DuckDB as DuckDB

    User->>App: Ask a question
    App->>Router: Detect intent, source, and output
    Router->>Schema: Request relevant tables
    Schema-->>App: Return exact table and column names
    App->>Ollama: Question + exact schema + SQL rules
    Ollama-->>App: One SELECT query
    App->>Validator: Parse and validate SQL AST

    alt SQL is valid
        Validator-->>App: Approved
        App->>DuckDB: Run read-only query
        DuckDB-->>App: Return result rows
        App-->>User: Text, table, or chart
    else SQL is invalid
        Validator-->>App: Return exact error
        App->>Ollama: Repair SQL using error and schema
        Ollama-->>App: Corrected SELECT query
    end
```

## Data Pipeline

The original Kaggle files are converted into a local DuckDB database before the
agent starts answering questions.

```mermaid
flowchart LR
    Kaggle["Kaggle ZIP or CSV files"] --> Extract["Extract files"]
    Extract --> Clean["Clean file and column names"]
    Clean --> Raw["Create train and test tables"]
    Raw --> Join["Create joined order and item views"]
    Join --> Semantic["Create semantic business views"]
    Semantic --> Catalog["Write schema_catalog.csv"]
    Catalog --> Retriever["Build TF-IDF schema retriever"]
    Semantic --> DB["ecommerce.duckdb"]
    Retriever --> Agent["Safe SQL Agent"]
    DB --> Agent
```

The current database contains:

| Type | Name | Rows | Purpose |
|---|---:|---:|---|
| Table | `train_orders` | 89,316 | Training order records |
| Table | `train_orderitems` | 89,316 | Training order item records |
| Table | `train_products` | 89,316 | Training product records |
| Table | `train_customers` | 89,316 | Training customer records |
| Table | `train_payments` | 89,316 | Training payment records |
| Table | `test_orders` | 38,279 | Test order records |
| View | `semantic_orders` | 89,316 | Order, payment, status, and customer analysis |
| View | `semantic_sales_items` | 2,529,486 | Item-level sales analysis |
| View | `semantic_product_category_sales` | 71 | Category totals and rankings |
| View | `semantic_monthly_sales` | 24 | Monthly sales and order trends |

## Semantic Layer

Raw datasets often contain technical names that are hard for a language model to
use correctly. The semantic layer gives the model a smaller and clearer set of
business views.

```mermaid
flowchart TD
    Orders["train_orders"] --> ItemView["semantic_sales_items"]
    Items["train_orderitems"] --> ItemView
    Products["train_products"] --> ItemView
    Customers["train_customers"] --> ItemView

    Orders --> OrderView["semantic_orders"]
    Payments["train_payments"] --> OrderView
    Customers --> OrderView

    ItemView --> CategoryView["semantic_product_category_sales"]
    ItemView --> MonthView["semantic_monthly_sales"]
```

### `semantic_sales_items`

Use this view for:

- Product and category sales
- Item revenue
- Shipping revenue
- Seller analysis
- Customer city and state
- Monthly item sales

Important columns:

`order_id`, `customer_id`, `order_status`, `order_purchase_timestamp`,
`order_month`, `product_id`, `product_category`, `seller_id`, `item_revenue`,
`shipping_revenue`, `item_total_value`, `customer_city`, and `customer_state`.

### `semantic_orders`

Use this view for:

- Payment value
- Payment type
- Payment installments
- Order status
- Customer location
- Monthly order analysis

### `semantic_product_category_sales`

This is a small pre-aggregated view for category ranking questions. It contains
order count, item count, item revenue, shipping revenue, and total sales value.

### `semantic_monthly_sales`

This is a small pre-aggregated view for monthly trend questions. It is usually
the best choice for questions such as:

```text
Show total revenue by month.
```

## Smart Schema Retrieval

Sending the full database schema for every question wastes context and can make
the model less accurate. QueryMind uses a local TF-IDF retriever with cosine
similarity.

```mermaid
flowchart LR
    Q["Question text"] --> Vector["TF-IDF vector"]
    Catalog["Schema catalog"] --> Matrix["Stored schema matrix"]
    Vector --> Score["Cosine similarity"]
    Matrix --> Score
    Score --> Rank["Rank relevant tables"]
    Rank --> Exact["Exact schema prompt"]
    Exact --> LLM["Local SQL model"]
```

The semantic views are always given high priority. Other tables are added only
when their names, columns, examples, or descriptions match the question.

The exact schema block contains:

- Table name
- Table description
- Column name
- DuckDB data type
- Example values

This makes it harder for the model to invent a column such as `revenue` when the
real column is `total_sales_value`.

## SQL Safety

The model output is never executed directly.

QueryMind uses `sqlglot` to parse the SQL into an AST. The validator checks the
real structure of the query instead of only searching for blocked words.

```mermaid
flowchart TD
    SQL["Model SQL output"] --> Parse["Parse with sqlglot"]
    Parse --> One{"Exactly one statement?"}
    One -->|No| Reject["Reject query"]
    One -->|Yes| Select{"SELECT only?"}
    Select -->|No| Reject
    Select -->|Yes| Ops{"Forbidden operation found?"}
    Ops -->|Yes| Reject
    Ops -->|No| Tables{"All tables are allowed?"}
    Tables -->|No| Reject
    Tables -->|Yes| Columns{"All columns exist?"}
    Columns -->|No| Reject
    Columns -->|Yes| Limit["Wrap query with row limit"]
    Limit --> ReadOnly["Run using read-only DuckDB connection"]
```

The validator blocks operations such as:

- `INSERT`
- `UPDATE`
- `DELETE`
- `DROP`
- `ALTER`
- `CREATE`
- `COPY`
- `ATTACH`
- `DETACH`
- `PRAGMA`
- Transaction commands

It also rejects:

- More than one SQL statement
- Unknown tables
- Unknown columns
- Invalid table aliases
- SQL that is not a `SELECT`

The approved query is wrapped with a final limit:

```sql
SELECT *
FROM (
    -- validated SELECT query
) AS safe_query
LIMIT 200;
```

## Auto-Repair Loop

Local models can still make mistakes. For example, the model may use an old
column name or a column that does not exist.

QueryMind sends the exact error back to the model and asks for a corrected query.

```mermaid
flowchart LR
    Generate["Generate SQL"] --> Validate["Validate and execute"]
    Validate -->|Success| Done["Return result"]
    Validate -->|Error| Error["Capture exact error"]
    Error --> Repair["Repair prompt"]
    Repair --> Generate
    Validate -->|Retry limit reached| Stop["Show clear error"]
```

The default maximum is two repair attempts. The repair prompt includes:

- The original user question
- The invalid SQL
- The validation or execution error
- The exact allowed schema
- The same `SELECT`-only safety rules

## CSV and Excel Upload Pipeline

Uploaded files stay in the current Streamlit session. They are registered as
in-memory DuckDB tables and are not written into the main database.

```mermaid
flowchart TD
    Upload["Upload CSV, XLSX, or XLS"] --> Read{"File type"}
    Read -->|CSV| CSV["Read with encoding fallback"]
    Read -->|Excel| Sheets["Read every worksheet"]
    CSV --> Clean["Normalize table and column names"]
    Sheets --> Clean
    Clean --> Check["Check file, row, and table limits"]
    Check --> Schema["Build uploaded schema"]
    Schema --> Preview["Show preview and name mapping"]
    Schema --> Register["Register Pandas DataFrame in DuckDB"]
    Register --> Query["Run validated SELECT query"]
```

Upload limits:

| Limit | Value |
|---|---:|
| Maximum file size | 50 MB |
| Maximum rows per table | 250,000 |
| Maximum uploaded tables | 20 |
| Maximum returned query rows | 200 |

Names are changed into safe SQL identifiers.

Example:

| Original name | SQL name |
|---|---|
| `My Sales.csv` | `uploaded_my_sales` |
| `Product Name` | `product_name` |
| `Units Sold` | `units_sold` |
| `Order` | `column_order` |

The app displays the complete name mapping so the user can see every change.

## Output Routing

The same SQL result can be shown in different ways. QueryMind chooses the output
based on the words and meaning of the question.

```mermaid
flowchart LR
    Result["Validated SQL result"] --> Mode{"Requested output"}
    Mode -->|Text| Summary["Local model writes a short answer"]
    Mode -->|Table| Grid["Streamlit data table"]
    Mode -->|Chart| Visual["Plotly visual analysis"]
    Summary --> Raw["Raw query result in an expander"]
    Visual --> Raw
```

### Text

Used for summaries, direct facts, totals, averages, and explanations.

Example:

```text
Summarize the uploaded data.
```

### Table

Used when the user asks for rows, records, details, or a list.

Example:

```text
List the top 20 products in a table.
```

### Chart

Used when the user asks for a chart, trend, distribution, comparison, or visual.

Example:

```text
Create a chart comparing revenue by product category.
```

Available chart types include:

- Vertical bar chart
- Ranked horizontal bar chart
- Time trend line
- Donut share chart
- Treemap
- Scatter chart
- Magnitude cards

## Project Structure

```text
QueryMind_Ai/
|
|-- Data/
|   |-- archive.zip
|   `-- raw/
|       `-- Ecommerce Order Dataset/
|           |-- train/
|           `-- test/
|
|-- Notebook/
|   |-- 00_Project_Setup.ipynb
|   |-- 01_Data_To_DuckDB.ipynb
|   |-- 02_Schema_Retrieval.ipynb
|   |-- 03_Safe_SQL_Agent.ipynb
|   |-- 04_Streamlit_App.ipynb
|   `-- 05_Run_All.ipynb
|
|-- Output/
|   |-- app/
|   |   `-- streamlit_app.py
|   |-- charts/
|   |   `-- latest_query_chart.html
|   |-- database/
|   |   `-- ecommerce.duckdb
|   `-- schema/
|       |-- schema_catalog.csv
|       `-- schema_retriever.joblib
|
|-- .gitignore
|-- README.md
`-- requirements.txt
```

## Notebook Guide

### `00_Project_Setup.ipynb`

Defines the project paths, creates the required folders, and checks the Python
packages.

### `01_Data_To_DuckDB.ipynb`

- Finds or extracts the dataset files
- Reads and cleans CSV files
- Creates DuckDB tables
- Creates joined views
- Creates the semantic layer
- Writes the schema catalog

### `02_Schema_Retrieval.ipynb`

- Reads the schema catalog
- Builds searchable schema text
- Trains the local TF-IDF vectorizer
- Saves the retriever bundle
- Tests schema retrieval

### `03_Safe_SQL_Agent.ipynb`

Contains the main agent logic:

- Exact schema prompt
- Ollama request
- SQL extraction
- AST validation
- Read-only execution
- Auto-repair
- Basic chart generation

### `04_Streamlit_App.ipynb`

Shows the Streamlit application path and the command used to start it.

### `05_Run_All.ipynb`

Runs the notebook pipeline in the correct order.

## Requirements

Recommended environment:

- Windows, Linux, or macOS
- Python 3.10 or newer
- Ollama
- At least 8 GB RAM
- More memory is recommended for the 7B model

Main Python packages:

- pandas
- duckdb
- sqlglot
- scikit-learn
- joblib
- requests
- plotly
- streamlit
- openpyxl
- xlrd
- notebook

## Installation

### 1. Clone the repository

```powershell
git clone https://github.com/mohmadAyman75/QueryMind_Ai.git
cd QueryMind_Ai
```

### 2. Create a virtual environment

PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Linux or macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Python packages

```powershell
py -m pip install --upgrade pip
py -m pip install -r requirements.txt
```

### 4. Install Ollama

Download Ollama from:

https://ollama.com/download

### 5. Download the local model

```powershell
ollama pull qwen2.5-coder:7b
```

### 6. Start Ollama

```powershell
ollama serve
```

Keep this terminal open.

## Dataset

The project uses the Ecommerce Order and Supply Chain Dataset from Kaggle:

https://www.kaggle.com/datasets/bytadit/ecommerce-order-dataset

The expected data folders are:

```text
Data/raw/Ecommerce Order Dataset/train/
Data/raw/Ecommerce Order Dataset/test/
```

Each folder contains customer, order, order item, payment, and product CSV files.

If the raw files or generated database are missing, run the notebooks in order.

## Build the Project

Start Jupyter:

```powershell
py -m notebook Notebook
```

Run:

1. `00_Project_Setup.ipynb`
2. `01_Data_To_DuckDB.ipynb`
3. `02_Schema_Retrieval.ipynb`
4. `03_Safe_SQL_Agent.ipynb`
5. `04_Streamlit_App.ipynb`

Or open:

```text
Notebook/05_Run_All.ipynb
```

and run all cells.

## Run the Streamlit App

Make sure Ollama is running, then use:

```powershell
py -m streamlit run Output\app\streamlit_app.py
```

Open:

```text
http://localhost:8501
```

## Using the App

### Ask about the built-in database

1. Keep the upload area empty.
2. Leave `Question Routing` on `Auto (model decides)`.
3. Enter a question.
4. Select `Generate and run SQL`.

Example questions:

```text
Show total revenue by month.
```

```text
Which product categories have the highest sales?
```

```text
List the number of orders by status in a table.
```

```text
Create a chart comparing payment types.
```

### Ask about an uploaded file

1. Upload a CSV or Excel file from the sidebar.
2. Check the generated table name.
3. Review the preview and column name mapping.
4. Ask a question about the file.

Example questions:

```text
Summarize the uploaded data.
```

```text
What is the average value of each numeric column?
```

```text
List the rows with the highest total value.
```

```text
Create a chart comparing sales by product.
```

### Select the data source manually

The sidebar contains four routing options:

- `Auto (model decides)`
- `E-commerce database`
- `Uploaded files`
- `All data sources`

Use a manual option when the question could match more than one source.

## Example Safe Query

Question:

```text
Show total revenue by month.
```

Possible generated SQL:

```sql
SELECT
    order_month,
    total_sales_value
FROM semantic_monthly_sales
ORDER BY order_month;
```

The query is parsed, validated, wrapped with a row limit, and then executed
through a read-only connection.

## Common Problems

### Ollama connection error

Error:

```text
Connection refused on localhost:11434
```

Fix:

```powershell
ollama serve
```

Then confirm that the model exists:

```powershell
ollama list
```

### Model not found

Fix:

```powershell
ollama pull qwen2.5-coder:7b
```

### Excel file cannot be opened

For XLSX:

```powershell
py -m pip install openpyxl
```

For old XLS files:

```powershell
py -m pip install xlrd
```

### Database or retriever is missing

Run:

```text
Notebook/01_Data_To_DuckDB.ipynb
Notebook/02_Schema_Retrieval.ipynb
```

### The model uses a wrong column

The validator will reject the query and send the exact error to the auto-repair
loop. If all repair attempts fail, open the `Available Schema` section and use
the displayed column name in the question.

### A chart is not created

Charts need useful categories, dates, or numeric columns. Ask for a grouped or
aggregated result, for example:

```text
Create a chart of total sales by category.
```

## Current Design Notes

- The project is local-first.
- The current schema retriever uses TF-IDF, not a remote embedding service.
- Uploaded files are available only during the active Streamlit session.
- SQL results are limited to 200 rows.
- Text summaries use at most the first 50 result rows.
- The current model is `qwen2.5-coder:7b`.
- The main database engine is DuckDB.
- The app does not allow data modification queries.

## Future Improvements

Useful next steps include:

- Replace TF-IDF with local sentence-transformer embeddings.
- Add saved chat history.
- Add support for multiple DuckDB or SQLite databases.
- Add user-selected joins between uploaded tables.
- Add data quality checks for missing values and duplicate rows.
- Add query execution time and result export.
- Add unit tests for SQL validation and upload parsing.
- Add a smaller model option for devices with limited memory.

## Technology Stack

| Area | Tool |
|---|---|
| Local language model | Qwen2.5-Coder 7B |
| Model runner | Ollama |
| Database | DuckDB |
| Data processing | Pandas |
| SQL parsing and validation | sqlglot |
| Schema retrieval | scikit-learn TF-IDF |
| Web interface | Streamlit |
| Charts | Plotly |
| Notebook environment | Jupyter Notebook |

## License and Data Notice

This repository does not currently include a separate software license file.
Check the original Kaggle dataset page for its current data license and usage
terms before redistributing the data or using it in a commercial system.
