import ollama
from database.db_connection import get_connection


def get_schema():

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("SHOW TABLES")
    tables = cursor.fetchall()

    schema = ""

    for table in tables:

        table_name = table[0]

        cursor.execute(f"DESCRIBE {table_name}")
        columns = cursor.fetchall()

        schema += f"\nTable: {table_name}\n"

        for col in columns:
            schema += f"{col[0]} ({col[1]})\n"

    cursor.close()
    conn.close()

    return schema


def generate_sql(question, schema):

    prompt = f"""
You are a MySQL expert.

Schema:
{schema}

Generate ONLY a SELECT SQL query.

Question:
{question}
"""

    response = ollama.chat(
        model="llama3.2:1b",
        messages=[{"role": "user", "content": prompt}]
    )

    return response["message"]["content"]


def run_sql(query):

    conn = get_connection()
    cursor = conn.cursor(dictionary=True)

    cursor.execute(query)

    result = cursor.fetchall()

    cursor.close()
    conn.close()

    return result


def ask_mysql_rag(question):

    schema = get_schema()

    sql_query = generate_sql(question, schema)

    if not sql_query.lower().startswith("select"):
        raise Exception("Only SELECT queries allowed")

    data = run_sql(sql_query)

    prompt = f"""
You are a MySQL expert.

IMPORTANT RULES:
- Use ONLY the column names exactly as defined in schema
- DO NOT invent column names
- DO NOT use aliases like T1, T2 unless necessary
- Use proper JOIN conditions
- Only use SELECT queries

Schema:
{schema}

Generate ONLY a valid MySQL SELECT query.

Question:
{question}
"""

    response = ollama.chat(
        model="llama3.2:1b",
        messages=[{"role": "user", "content": prompt}]
    )

    return {
        "sql": sql_query,
        "data": data,
        "answer": response["message"]["content"]
    }