import os
from openai import OpenAI

# the newest OpenAI model is "gpt-4o" which was released May 13, 2024.
# do not change this unless explicitly requested by the user
def parse_math_query(query):
    """
    Parse natural language math queries into mathematical expressions using OpenAI API.
    
    Args:
        query (str): Natural language description of a mathematical function
        
    Returns:
        str: Mathematical expression in SymPy format
    """
    try:
        # Get API key from environment variables
        OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
        if not OPENAI_API_KEY:
            raise ValueError("OpenAI API key not found. Please set OPENAI_API_KEY environment variable.")
        
        client = OpenAI(api_key=OPENAI_API_KEY)
        
        # System prompt to guide the AI in converting natural language to math expressions
        system_prompt = """You are a mathematical expression parser. Convert natural language descriptions of multivariable functions into SymPy-compatible mathematical expressions.

Rules:
1. Use 'x' and 'y' as variables for 2D functions
2. Use standard mathematical functions: sin, cos, tan, exp, log, sqrt, etc.
3. Use ** for exponentiation (not ^)
4. Return only the mathematical expression, no explanations
5. For ambiguous requests, assume f(x,y) format
6. Use proper SymPy syntax

Examples:
- "x squared plus y squared" → "x**2 + y**2"
- "sine of x times cosine of y" → "sin(x) * cos(y)"
- "exponential of negative x plus y" → "exp(-x + y)"
- "x to the power of 2 minus y cubed" → "x**2 - y**3"""

        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Convert this to a mathematical expression: {query}"}
            ],
            max_tokens=150,
            temperature=0.1  # Low temperature for consistent parsing
        )
        
        expression = response.choices[0].message.content.strip()
        
        # Clean up the expression (remove quotes, extra spaces, etc.)
        expression = expression.replace('"', '').replace("'", '').strip()
        
        return expression
        
    except Exception as e:
        # If AI parsing fails, try to detect simple patterns
        if "=" in query:
            # Extract expression after = sign
            parts = query.split("=")
            if len(parts) >= 2:
                return parts[-1].strip()
        
        # Return the original query as fallback
        return query

def extract_function_from_query(query):
    """
    Extract mathematical function from various query formats.
    
    Args:
        query (str): User input query
        
    Returns:
        str: Cleaned mathematical expression
    """
    # Remove common prefixes
    prefixes_to_remove = [
        "plot", "graph", "show", "display", "draw", "visualize",
        "f(x,y)", "f(x, y)", "function", "equation"
    ]
    
    cleaned = query.lower()
    for prefix in prefixes_to_remove:
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix):].strip()
            if cleaned.startswith("="):
                cleaned = cleaned[1:].strip()
            break
    
    return cleaned if cleaned else query
