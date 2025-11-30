import dspy


class RouteQuery(dspy.Signature):    
    question = dspy.InputField(desc="User's retail analytics question")
    route = dspy.OutputField(
        desc="Classification: 'rag' (policy/docs only), 'sql' (pure DB query), or 'hybrid' (needs both)"
    )


class GenerateSQL(dspy.Signature):    
    question = dspy.InputField(desc="Natural language question about retail data")
    schema = dspy.InputField(desc="Database schema (tables, columns)")
    context = dspy.InputField(desc="Additional context from documents (dates, definitions, etc.)")
    sql = dspy.OutputField(desc="Valid SQLite query to answer the question")


class SynthesizeAnswer(dspy.Signature):    
    question = dspy.InputField(desc="Original question")
    sql_results = dspy.InputField(desc="Results from SQL execution")
    doc_context = dspy.InputField(desc="Relevant document chunks")
    format_hint = dspy.InputField(desc="Expected output format (int, float, dict, list)")
    answer = dspy.OutputField(desc="Final answer matching the format_hint exactly")


class RouterModule(dspy.Module):
    
    def __init__(self):
        super().__init__()
        self.predictor = dspy.ChainOfThought(RouteQuery)
    
    def forward(self, question: str) -> str:
        result = self.predictor(question=question)
        route = result.route.lower().strip()
        
        if route not in ['rag', 'sql', 'hybrid']:
            route = 'hybrid'
        
        return route


class NLToSQLModule(dspy.Module):    
    def __init__(self):
        super().__init__()
        self.predictor = dspy.ChainOfThought(GenerateSQL)
    
    def forward(self, question: str, schema: str, context: str = "") -> str:
        result = self.predictor(
            question=question,
            schema=schema,
            context=context
        )
        
        sql = result.sql.strip()
        
        if sql.startswith('```'):
            lines = sql.split('\n')
            sql = '\n'.join(lines[1:-1] if lines[-1].strip() == '```' else lines[1:])
        
        sql = sql.replace('```sql', '').replace('```', '').strip()
        
        return sql


class SynthesizerModule(dspy.Module):
    
    def __init__(self):
        super().__init__()
        self.predictor = dspy.ChainOfThought(SynthesizeAnswer)
    
    def forward(self, question: str, sql_results: str, doc_context: str, format_hint: str):
        result = self.predictor(
            question=question,
            sql_results=sql_results,
            doc_context=doc_context,
            format_hint=format_hint
        )
        
        return result.answer