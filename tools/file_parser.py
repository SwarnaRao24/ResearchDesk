import pdfplumber
import pandas as pd
import io
from pathlib import Path


SUPPORTED_EXTENSIONS = {".pdf", ".csv", ".xlsx", ".xls", ".txt"}


def parse_file(file_bytes: bytes, filename: str) -> dict:
    """
    Parse uploaded file and return extracted text content.
    Supports PDF, CSV, Excel, and plain text.
    """
    ext = Path(filename).suffix.lower()

    if ext not in SUPPORTED_EXTENSIONS:
        return {
            "success": False,
            "content": "",
            "error": f"Unsupported file type: {ext}. Supported: {', '.join(SUPPORTED_EXTENSIONS)}"
        }

    try:
        if ext == ".pdf":
            return _parse_pdf(file_bytes)
        elif ext == ".csv":
            return _parse_csv(file_bytes)
        elif ext in {".xlsx", ".xls"}:
            return _parse_excel(file_bytes)
        elif ext == ".txt":
            return _parse_text(file_bytes)

    except Exception as e:
        return {
            "success": False,
            "content": "",
            "error": f"Failed to parse {filename}: {str(e)}"
        }


def _parse_pdf(file_bytes: bytes) -> dict:
    content_parts = []

    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        total_pages = len(pdf.pages)

        for i, page in enumerate(pdf.pages):
            text = page.extract_text()
            if text:
                content_parts.append(f"--- Page {i + 1} ---\n{text.strip()}")

            # Extract tables if present
            tables = page.extract_tables()
            for j, table in enumerate(tables):
                if table:
                    df = pd.DataFrame(table[1:], columns=table[0])
                    content_parts.append(
                        f"--- Table {j + 1} on Page {i + 1} ---\n{df.to_string(index=False)}"
                    )

    return {
        "success": True,
        "content": "\n\n".join(content_parts),
        "metadata": {"total_pages": total_pages, "type": "pdf"},
        "error": None
    }


def _parse_csv(file_bytes: bytes) -> dict:
    df = pd.read_csv(io.BytesIO(file_bytes))
    summary = f"Shape: {df.shape[0]} rows x {df.shape[1]} columns\n\n"
    summary += f"Columns: {', '.join(df.columns.tolist())}\n\n"
    summary += f"Preview (first 50 rows):\n{df.head(50).to_string(index=False)}\n\n"

    # Basic numeric summary for financial data
    numeric_cols = df.select_dtypes(include='number')
    if not numeric_cols.empty:
        summary += f"Numeric Summary:\n{numeric_cols.describe().to_string()}"

    return {
        "success": True,
        "content": summary,
        "metadata": {"rows": df.shape[0], "columns": df.shape[1], "type": "csv"},
        "error": None
    }


def _parse_excel(file_bytes: bytes) -> dict:
    excel_file = pd.ExcelFile(io.BytesIO(file_bytes))
    all_sheets = []

    for sheet_name in excel_file.sheet_names:
        df = pd.read_excel(io.BytesIO(file_bytes), sheet_name=sheet_name)
        sheet_content = f"=== Sheet: {sheet_name} ===\n"
        sheet_content += f"Shape: {df.shape[0]} rows x {df.shape[1]} columns\n"
        sheet_content += f"Columns: {', '.join(df.columns.astype(str).tolist())}\n\n"
        sheet_content += df.head(50).to_string(index=False)
        all_sheets.append(sheet_content)

    return {
        "success": True,
        "content": "\n\n".join(all_sheets),
        "metadata": {"sheets": excel_file.sheet_names, "type": "excel"},
        "error": None
    }


def _parse_text(file_bytes: bytes) -> dict:
    content = file_bytes.decode("utf-8", errors="ignore")
    return {
        "success": True,
        "content": content,
        "metadata": {"type": "txt"},
        "error": None
    }