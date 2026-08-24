import os
from dotenv import load_dotenv
from hdbcli import dbapi
load_dotenv()

connection = dbapi.connect(
    address = os.getenv("HANA_HOST"),
    port = os.getenv("HANA_PORT"),
    user = os.getenv("HANA_USER"),
    password= os.getenv("HANA_PASSWORD")
)

cursor = connection.cursor();

cursor.execute("SELECT TABLE_NAME FROM TABLES")
for row in cursor.fetchall():
    print(row[0])