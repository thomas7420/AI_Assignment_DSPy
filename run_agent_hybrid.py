"""Main entry point for the Retail Analytics Copilot."""
import click
import json
import dspy
from rich.console import Console
from rich.progress import Progress
from agent.graph_hybrid import HybridAgent
console = Console()


def setup_dspy():
    try:
        lm = dspy.LM(
            model="ollama/phi3.5:3.8b-mini-instruct-q4_K_M",
            api_base="http://localhost:11434",
            max_tokens=1000,
            temperature=0.1
        )
        dspy.settings.configure(lm=lm)
        console.print("[green]✓[/green] DSPy configured with Ollama Phi-3.5")
    except Exception as e:
        console.print(f"[yellow]Warning:[/yellow] Could not configure Ollama: {e}")
        console.print("[yellow]Attempting to continue with default settings...[/yellow]")


@click.command()
@click.option('--batch', required=True, type=click.Path(exists=True), 
              help='Path to input JSONL file with questions')
@click.option('--out', required=True, type=click.Path(), 
              help='Path to output JSONL file for results')
@click.option('--db', default='data/northwind.sqlite', 
              help='Path to Northwind database')
@click.option('--docs', default='docs', 
              help='Path to documents directory')
@click.option('--verbose', is_flag=True, 
              help='Print trace for each question')
def main(batch: str, out: str, db: str, docs: str, verbose: bool):

    console.print("\n[bold blue]🤖 Retail Analytics Copilot[/bold blue]\n")
    
    setup_dspy()
    
    console.print(f"[cyan]Initializing agent...[/cyan]")
    try:
        agent = HybridAgent(db_path=db, docs_dir=docs)
        console.print("[green]✓[/green] Agent initialized")
    except Exception as e:
        console.print(f"[red]✗[/red] Failed to initialize agent: {e}")
        return
    
    # Load questions
    console.print(f"\n[cyan]Loading questions from {batch}...[/cyan]")
    questions = []
    with open(batch, 'r') as f:
        for line in f:
            questions.append(json.loads(line))
    console.print(f"[green]✓[/green] Loaded {len(questions)} questions\n")
    
    # Process questions
    results = []
    
    with Progress() as progress:
        task = progress.add_task("[cyan]Processing questions...", total=len(questions))
        
        for q in questions:
            console.print(f"\n[bold]Question {q['id']}:[/bold]")
            console.print(f"  {q['question']}")
            
            try:
                # Run agent
                result = agent.run(q['question'], q['format_hint'])
                
                # Build output
                output = {
                    "id": q['id'],
                    "final_answer": result['final_answer'],
                    "sql": result['sql'],
                    "confidence": result['confidence'],
                    "explanation": result['explanation'],
                    "citations": result['citations']
                }
                
                results.append(output)
                
                # Print result
                console.print(f"[green]  Answer:[/green] {result['final_answer']}")
                console.print(f"[dim]  Confidence: {result['confidence']:.2f}[/dim]")
                
                if verbose and result.get('trace'):
                    console.print("\n[dim]  Trace:[/dim]")
                    for trace_line in result['trace']:
                        console.print(f"[dim]    {trace_line}[/dim]")
                
            except Exception as e:
                console.print(f"[red]  Error:[/red] {e}")
                
                # Add error result
                output = {
                    "id": q['id'],
                    "final_answer": None,
                    "sql": "",
                    "confidence": 0.0,
                    "explanation": f"Error: {str(e)}",
                    "citations": []
                }
                results.append(output)
            
            progress.update(task, advance=1)
    
    # Write results
    console.print(f"\n[cyan]Writing results to {out}...[/cyan]")
    with open(out, 'w') as f:
        for result in results:
            f.write(json.dumps(result) + '\n')
    
    console.print(f"[green]✓[/green] Done! Results written to {out}\n")
    
    # Summary
    success_count = sum(1 for r in results if r['final_answer'] is not None)
    console.print(f"[bold]Summary:[/bold]")
    console.print(f"  Total questions: {len(questions)}")
    console.print(f"  Successful: {success_count}")
    console.print(f"  Failed: {len(questions) - success_count}")
    console.print(f"  Success rate: {success_count/len(questions)*100:.1f}%\n")


if __name__ == '__main__':
    main()