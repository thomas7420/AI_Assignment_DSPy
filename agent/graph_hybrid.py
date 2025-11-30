from typing import TypedDict, List, Dict, Any
from langgraph.graph import StateGraph, END
import json
import re
from agent.dspy_signatures import RouterModule, NLToSQLModule, SynthesizerModule
from agent.rag.retrieval import SimpleRetriever
from agent.tools.sqlite_tool import SQLiteTool


class AgentState(TypedDict):
    question: str
    format_hint: str
    route: str
    
    doc_chunks: List[Dict[str, Any]]
    doc_context: str
    
    sql: str
    sql_result: Dict[str, Any]
    tables_used: List[str]
    
    constraints: Dict[str, Any]
    
    final_answer: Any
    confidence: float
    explanation: str
    citations: List[str]
    
    error: str
    repair_count: int
    trace: List[str]


class HybridAgent:
    
    def __init__(self, db_path: str = "/home/SSD1/thomas_lafaz/ass/data/northwind.sqlite", docs_dir: str = "docs"):
        self.retriever = SimpleRetriever(docs_dir)
        self.db_tool = SQLiteTool(db_path)
        
        # DSPy modules
        self.router = RouterModule()
        self.nl_to_sql = NLToSQLModule()
        self.synthesizer = SynthesizerModule()
        
        # Build graph
        self.graph = self._build_graph()
    
    def _build_graph(self) -> StateGraph:
        workflow = StateGraph(AgentState)
        
        # Add nodes
        workflow.add_node("route", self._route_node)
        workflow.add_node("retrieve", self._retrieve_node)
        workflow.add_node("plan", self._plan_node)
        workflow.add_node("generate_sql", self._generate_sql_node)
        workflow.add_node("execute_sql", self._execute_sql_node)
        workflow.add_node("synthesize", self._synthesize_node)
        workflow.add_node("repair", self._repair_node)
        
        workflow.set_entry_point("route")
        
        workflow.add_conditional_edges(
            "route",
            self._route_decision,
            {
                "rag_only": "retrieve",
                "sql_only": "plan",
                "hybrid": "retrieve"
            }
        )
        
        workflow.add_edge("retrieve", "plan")
        workflow.add_edge("plan", "generate_sql")
        workflow.add_edge("generate_sql", "execute_sql")
        
        workflow.add_conditional_edges(
            "execute_sql",
            self._check_sql_success,
            {
                "success": "synthesize",
                "repair": "repair",
                "fail": "synthesize"
            }
        )
        
        workflow.add_edge("repair", "generate_sql")
        
        workflow.add_conditional_edges(
            "synthesize",
            self._check_synthesis,
            {
                "success": END,
                "repair": "repair",
                "done": END
            }
        )
        
        return workflow.compile()
    
    def _route_node(self, state: AgentState) -> AgentState:
        state["trace"].append("ROUTE: Classifying query")
        
        route = self.router.forward(state["question"])
        state["route"] = route
        
        state["trace"].append(f"ROUTE: Classified as '{route}'")
        return state
    
    def _route_decision(self, state: AgentState) -> str:
        route = state["route"]
        
        if "rag" in route and "sql" not in route:
            return "rag_only"
        elif "sql" in route and "rag" not in route:
            return "sql_only"
        else:
            return "hybrid"
    
    def _retrieve_node(self, state: AgentState) -> AgentState:
        state["trace"].append("RETRIEVE: Searching documents")
        
        results = self.retriever.retrieve(state["question"], top_k=3)
        
        state["doc_chunks"] = [
            {
                "chunk_id": chunk.chunk_id,
                "content": chunk.content,
                "source": chunk.source,
                "score": score
            }
            for chunk, score in results
        ]
        
        # Build context string
        context_parts = []
        for item in state["doc_chunks"]:
            context_parts.append(f"[{item['chunk_id']}]: {item['content']}")
        
        state["doc_context"] = "\n\n".join(context_parts)
        
        state["trace"].append(f"RETRIEVE: Found {len(results)} chunks")
        return state
    
    def _plan_node(self, state: AgentState) -> AgentState:
        state["trace"].append("PLAN: Extracting constraints")
        
        constraints = {}
        
        if state.get("doc_context"):
            date_pattern = r'(\d{4}-\d{2}-\d{2})'
            dates = re.findall(date_pattern, state["doc_context"])
            if dates:
                constraints["dates"] = dates
        
        categories = ["Beverages", "Condiments", "Confections", "Dairy Products", 
                     "Grains/Cereals", "Meat/Poultry", "Produce", "Seafood"]
        
        for cat in categories:
            if cat.lower() in state["question"].lower() or \
               (state.get("doc_context") and cat in state["doc_context"]):
                constraints.setdefault("categories", []).append(cat)
        
        state["constraints"] = constraints
        state["trace"].append(f"PLAN: Extracted constraints: {constraints}")
        
        return state
    
    def _generate_sql_node(self, state: AgentState) -> AgentState:
        state["trace"].append("GENERATE_SQL: Creating query")
        
        if state["route"] == "rag":
            state["sql"] = ""
            state["trace"].append("GENERATE_SQL: Skipped (RAG-only)")
            return state
        
        schema = self.db_tool.get_schema()
        context = state.get("doc_context", "")
        
        # Add constraints to context
        if state.get("constraints"):
            context += f"\n\nConstraints: {json.dumps(state['constraints'])}"
        
        sql = self.nl_to_sql.forward(
            question=state["question"],
            schema=schema,
            context=context
        )
        
        state["sql"] = sql
        state["trace"].append(f"GENERATE_SQL: {sql[:100]}...")
        
        return state
    
    def _execute_sql_node(self, state: AgentState) -> AgentState:
        state["trace"].append("EXECUTE: Running SQL")
        
        if not state.get("sql"):
            state["sql_result"] = {"columns": [], "rows": [], "error": None}
            state["tables_used"] = []
            return state
        
        # Execute
        result = self.db_tool.execute_query(state["sql"])
        state["sql_result"] = result
        
        # Extract tables
        if result["error"] is None:
            state["tables_used"] = self.db_tool.get_tables_used(state["sql"])
        else:
            state["tables_used"] = []
        
        if result["error"]:
            state["trace"].append(f"EXECUTE: ERROR - {result['error']}")
        else:
            state["trace"].append(f"EXECUTE: Success - {len(result['rows'])} rows")
        
        return state
    
    def _check_sql_success(self, state: AgentState) -> str:
        result = state.get("sql_result", {})
        repair_count = state.get("repair_count", 0)
        
        if result.get("error"):
            if repair_count < 2:
                return "repair"
            else:
                return "fail"
        
        return "success"
    
    def _synthesize_node(self, state: AgentState) -> AgentState:
        state["trace"].append("SYNTHESIZE: Creating final answer")
        
        # Prepare SQL results as string
        sql_results_str = ""
        if state.get("sql_result") and state["sql_result"].get("rows"):
            result = state["sql_result"]
            sql_results_str = f"Columns: {result['columns']}\nRows: {result['rows']}"
        
        # Use synthesizer
        answer_str = self.synthesizer.forward(
            question=state["question"],
            sql_results=sql_results_str or "No SQL results",
            doc_context=state.get("doc_context", "No document context"),
            format_hint=state["format_hint"]
        )
        
        final_answer = self._parse_answer(answer_str, state["format_hint"])
        state["final_answer"] = final_answer
        
        citations = []
        
        if state.get("tables_used"):
            citations.extend(state["tables_used"])
        
        for chunk in state.get("doc_chunks", []):
            if chunk["score"] > 0.1:  # Only cite relevant chunks
                citations.append(chunk["chunk_id"])
        
        state["citations"] = list(set(citations))  
        
        confidence = self._calculate_confidence(state)
        state["confidence"] = confidence
        
        # Generate explanation
        state["explanation"] = self._generate_explanation(state)
        
        state["trace"].append(f"SYNTHESIZE: Answer = {final_answer}")
        
        return state
    
    def _check_synthesis(self, state: AgentState) -> str:
        repair_count = state.get("repair_count", 0)
        
        # Check if answer matches format
        if state.get("final_answer") is None and repair_count < 2:
            return "repair"
        
        return "done"
    
    def _repair_node(self, state: AgentState) -> AgentState:
        """Node 7: Repair failed SQL or synthesis."""
        repair_count = state.get("repair_count", 0)
        state["repair_count"] = repair_count + 1
        
        state["trace"].append(f"REPAIR: Attempt {repair_count + 1}")
        
        # Add error context
        if state.get("sql_result", {}).get("error"):
            state["error"] = state["sql_result"]["error"]
        
        return state
    
    def _parse_answer(self, answer_str: str, format_hint: str) -> Any:
        """Parse answer string into the correct type."""
        answer_str = answer_str.strip()
        
        try:
            if format_hint == "int":
                # Extract first integer
                match = re.search(r'-?\d+', answer_str)
                return int(match.group()) if match else None
            
            elif format_hint == "float":
                # Extract first float
                match = re.search(r'-?\d+\.?\d*', answer_str)
                return round(float(match.group()), 2) if match else None
            
            elif format_hint.startswith("{") or format_hint.startswith("list"):
                # Try to parse JSON
                # First, try to find JSON in the string
                json_match = re.search(r'(\{.*\}|\[.*\])', answer_str, re.DOTALL)
                if json_match:
                    return json.loads(json_match.group(1))
                
                # Otherwise try the whole string
                return json.loads(answer_str)
            
            else:
                return answer_str
        
        except Exception as e:
            # Return raw string if parsing fails
            return answer_str
    
    def _calculate_confidence(self, state: AgentState) -> float:
        """Calculate confidence score."""
        confidence = 0.5  # Base confidence
        
        # Increase for successful SQL
        if state.get("sql_result") and not state["sql_result"].get("error"):
            confidence += 0.2
        
        # Increase for document relevance
        if state.get("doc_chunks"):
            avg_score = sum(c["score"] for c in state["doc_chunks"]) / len(state["doc_chunks"])
            confidence += avg_score * 0.2
        
        # Decrease for repairs
        repair_count = state.get("repair_count", 0)
        confidence -= repair_count * 0.1
        
        return round(max(0.0, min(1.0, confidence)), 2)
    
    def _generate_explanation(self, state: AgentState) -> str:
        """Generate brief explanation."""
        parts = []
        
        if state.get("route") == "rag":
            parts.append("Answer from policy documents.")
        elif state.get("route") == "sql":
            parts.append("Answer from database query.")
        else:
            parts.append("Answer from documents and database.")
        
        if state.get("repair_count", 0) > 0:
            parts.append(f"Required {state['repair_count']} repair(s).")
        
        return " ".join(parts)
    
    def run(self, question: str, format_hint: str) -> Dict[str, Any]:
        """Run the agent on a single question."""
        initial_state = {
            "question": question,
            "format_hint": format_hint,
            "route": "",
            "doc_chunks": [],
            "doc_context": "",
            "sql": "",
            "sql_result": {},
            "tables_used": [],
            "constraints": {},
            "final_answer": None,
            "confidence": 0.0,
            "explanation": "",
            "citations": [],
            "error": "",
            "repair_count": 0,
            "trace": []
        }
        
        final_state = self.graph.invoke(initial_state)
        
        return {
            "final_answer": final_state.get("final_answer"),
            "sql": final_state.get("sql", ""),
            "confidence": final_state.get("confidence", 0.0),
            "explanation": final_state.get("explanation", ""),
            "citations": final_state.get("citations", []),
            "trace": final_state.get("trace", [])
        }