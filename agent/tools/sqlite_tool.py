import sqlite3
import re
from pathlib import Path
from typing import List, Dict, Any, Tuple


class SQLiteTool:
   
    
    def __init__(self, db_path: str = "/home/SSD1/thomas_lafaz/ass/data/northwind.sqlite"):
        self.db_path = Path(db_path)
        if not self.db_path.exists():
            raise FileNotFoundError(f"Database not found: {db_path}")
        
        self.schema = self._load_schema()
        print(self.schema)
    
    def _load_schema(self) -> str:
        """Load database schema using PRAGMA commands."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Get all tables
        cursor.execute("""
            SELECT name FROM sqlite_master 
            WHERE type='table' AND name NOT LIKE 'sqlite_%'
            ORDER BY name
        """)
        print(cursor.fetchall())
        tables = [row[0] for row in cursor.fetchall()]
        
        schema_lines = ["Database Schema (Northwind):"]
        
        for table in tables:
            # Get columns for each table
            cursor.execute(f"PRAGMA table_info({table})")
            columns = cursor.fetchall()
            
            col_strs = [f"{col[1]} ({col[2]})" for col in columns]
            schema_lines.append(f"  {table}: {', '.join(col_strs)}")
        
        conn.close()
        return "\n".join(schema_lines)
    
    def get_schema(self) -> str:
        return self.schema
    
    def execute_query(self, sql: str) -> Dict[str, Any]:
        
        try:
            print(sql)
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute(sql)
            
            # Get column names
            columns = [desc[0] for desc in cursor.description] if cursor.description else []
            
            # Fetch all rows
            rows = cursor.fetchall()
            
            conn.close()
            
            return {
                "columns": columns,
                "rows": rows,
                "error": None
            }
        
        except Exception as e:
            return {
                "columns": [],
                "rows": [],
                "error": str(e)
            }
    
    def get_tables_used(self, sql: str) -> List[str]:
        tables = []
        
        # Common Northwind tables
        known_tables = [
            "Orders", "Order Details", "Products", "Customers", 
            "Categories", "Suppliers", "Employees", "Shippers",
            "orders", "order_items", "products", "customers"  # lowercase views
        ]
        
        sql_upper = sql.upper()
        
        for table in known_tables:
            # Check for table name in FROM or JOIN clauses
            patterns = [
                rf'\bFROM\s+["\']?{re.escape(table)}["\']?\b',
                rf'\bJOIN\s+["\']?{re.escape(table)}["\']?\b',
            ]
            
            for pattern in patterns:
                if re.search(pattern, sql_upper, re.IGNORECASE):
                    # Normalize table name
                    if table.lower() == "order_items":
                        tables.append("Order Details")
                    elif table.lower() in ["orders", "products", "customers"]:
                        tables.append(table.capitalize())
                    else:
                        tables.append(table)
                    break
        
        return list(set(tables))  # Remove duplicates
    
    def validate_sql(self, sql: str) -> Tuple[bool, str]:

        # Basic validation
        sql = sql.strip()
        
        if not sql:
            return False, "Empty SQL query"
        
        # Check for dangerous operations
        dangerous_keywords = ['DROP', 'DELETE', 'INSERT', 'UPDATE', 'ALTER', 'CREATE']
        sql_upper = sql.upper()
        
        for keyword in dangerous_keywords:
            if keyword in sql_upper:
                return False, f"Dangerous operation not allowed: {keyword}"
        
        # Try to explain the query (lightweight validation)
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute(f"EXPLAIN QUERY PLAN {sql}")
            conn.close()
            return True, ""
        except Exception as e:
            return False, str(e)