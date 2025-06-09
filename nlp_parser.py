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
            # Try fallback parsing without AI
            return fallback_parse(query)
        
        client = OpenAI(api_key=OPENAI_API_KEY)
        
        # Enhanced system prompt with more examples and better instructions
        system_prompt = """You are a mathematical expression parser specialized in multivariable calculus. Convert natural language descriptions into SymPy-compatible mathematical expressions using ONLY x and y as variables.

CRITICAL RULES:
1. ONLY use variables 'x' and 'y' 
2. Use ** for exponentiation (never ^)
3. Use * for multiplication explicitly
4. Return ONLY the mathematical expression, no explanations or extra text
5. Use standard Python/SymPy function names

FUNCTION MAPPINGS:
- "squared" or "to the power of 2" → **2
- "cubed" or "to the power of 3" → **3
- "sine" or "sin" → sin()
- "cosine" or "cos" → cos()
- "tangent" or "tan" → tan()
- "exponential" or "e to the power" → exp()
- "natural log" or "ln" → log()
- "square root" → sqrt()
- "absolute value" → abs()

EXAMPLES:
Input: "x squared plus y squared"
Output: x**2 + y**2

Input: "sine of x times cosine of y"
Output: sin(x) * cos(y)

Input: "paraboloid"
Output: x**2 + y**2

Input: "saddle point"
Output: x**2 - y**2

Input: "Gaussian function"
Output: exp(-(x**2 + y**2))

Input: "x cubed minus 3 times x times y squared"
Output: x**3 - 3*x*y**2

Convert the following description to a mathematical expression:"""

        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": query}
            ],
            max_tokens=100,
            temperature=0.0  # Zero temperature for consistent parsing
        )
        
        expression = response.choices[0].message.content or ""
        expression = expression.strip()
        
        # Clean up the expression thoroughly
        expression = clean_expression(expression)
        
        # Validate the parsed expression
        if validate_parsed_expression(expression):
            return expression
        else:
            # If validation fails, try fallback
            return fallback_parse(query)
        
    except Exception as e:
        # If AI parsing fails completely, use fallback
        return fallback_parse(query)

def clean_expression(expression):
    """Clean and standardize the mathematical expression."""
    # Remove quotes, backticks, and extra whitespace
    expression = expression.replace('"', '').replace("'", '').replace('`', '').strip()
    
    # Remove common prefixes that might be included
    prefixes = ['expression:', 'output:', 'result:', 'answer:']
    for prefix in prefixes:
        if expression.lower().startswith(prefix):
            expression = expression[len(prefix):].strip()
    
    # Replace common incorrect notations
    expression = expression.replace('^', '**')  # Fix exponentiation
    expression = expression.replace('ln(', 'log(')  # SymPy uses log for natural log
    
    return expression

def validate_parsed_expression(expression):
    """Quick validation of parsed expression."""
    try:
        import sympy as sp
        from sympy.abc import x, y
        
        # Try to parse with SymPy
        expr = sp.sympify(expression)
        
        # Check if it only contains x, y, and constants
        variables = expr.free_symbols
        allowed_vars = {x, y}
        
        return variables.issubset(allowed_vars)
    except:
        return False

def fallback_parse(query):
    """Fallback parsing without AI for common patterns."""
    query_lower = query.lower().strip()
    
    # Common pattern mappings
    patterns = {
        'paraboloid': 'x**2 + y**2',
        'saddle': 'x**2 - y**2',
        'saddle point': 'x**2 - y**2',
        'gaussian': 'exp(-(x**2 + y**2))',
        'bell curve': 'exp(-(x**2 + y**2))',
        'cone': 'sqrt(x**2 + y**2)',
        'monkey saddle': 'x**3 - 3*x*y**2',
        'x squared plus y squared': 'x**2 + y**2',
        'x^2 + y^2': 'x**2 + y**2',
        'sin(x)*cos(y)': 'sin(x)*cos(y)',
        'sine x cosine y': 'sin(x)*cos(y)',
    }
    
    # Check for direct pattern matches
    for pattern, expression in patterns.items():
        if pattern in query_lower:
            return expression
    
    # Try to extract mathematical expression if it contains =
    if "=" in query:
        parts = query.split("=")
        if len(parts) >= 2:
            candidate = parts[-1].strip()
            # Clean up the candidate
            candidate = candidate.replace('^', '**')
            return candidate
    
    # If nothing else works, try to clean the input directly
    cleaned = query.replace('^', '**').replace('ln(', 'log(')
    
    # Basic pattern replacements
    replacements = {
        'x squared': 'x**2',
        'y squared': 'y**2',
        'x cubed': 'x**3',
        'y cubed': 'y**3',
        'sine': 'sin',
        'cosine': 'cos',
        'times': '*',
        'plus': '+',
        'minus': '-',
    }
    
    for old, new in replacements.items():
        cleaned = cleaned.replace(old, new)
    
    return cleaned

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
