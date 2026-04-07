import mysql.connector

db_config = {
    "host": "127.0.0.1",
    "user": "root",
    "password": "",
    "database": "rag_mysql"
}

def get_connection():
    return mysql.connector.connect(**db_config)