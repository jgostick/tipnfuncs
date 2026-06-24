"""
Helper functions for formatting equations and units in Quarto documents.
"""
import inspect
import re
import latexify
from latexify.codegen import expression_rules
from pint import UnitRegistry

__all__ = ['fmt', 'func_to_latex', 'format_for_latex', 'equation_parts', 'convert_subscripts']

# Note: The functions in this file are 100% vibe coded using Opus 4.5.

# Module-level UnitRegistry for wrapping plain numbers
_ureg = UnitRegistry()


def convert_subscripts(latex_str):
    """
    Convert underscore variable names to LaTeX subscript notation.
    
    Transforms \\mathrm{L\\_disk} to L_{disk} for proper subscript rendering.
    If the subscript is a Greek letter name (e.g., beta), it becomes L_{\\beta}.
    If the base is a Greek letter name (e.g., eta_subscript), it becomes \\eta_{subscript}.
    
    Parameters
    ----------
    latex_str : str
        LaTeX string potentially containing escaped underscores
    
    Returns
    -------
    str
        LaTeX string with proper subscript notation
    """
    # Get the set of Greek letter names from latexify
    greek_letters = expression_rules.MATH_SYMBOLS
    
    def replace_with_greek(match):
        base = match.group(1)
        subscript = match.group(2)
        # Check if base is a Greek letter name
        if base in greek_letters:
            base_str = f'\\{base}'
        else:
            base_str = base
        # Check if subscript is a Greek letter name
        if subscript in greek_letters:
            return f'{base_str}_{{\\{subscript}}}'
        return f'{base_str}_{{{subscript}}}'
    
    # Pattern: \mathrm{letter(s)\_subscript}
    pattern = r'\\mathrm\{([A-Za-z]+)\\_([A-Za-z0-9]+)\}'
    return re.sub(pattern, replace_with_greek, latex_str)


def fmt(q, n=3, c=False, L=False, b=True):
    """
    Format pint quantities or plain numbers for inline display.
    
    Parameters
    ----------
    q : pint.Quantity or number
        The quantity or number to format
    n : int
        Number of significant figures (default: 3)
    c : bool
        If True, convert to compact units (default: False, only applies to pint quantities)
    L : bool
        If True, use LaTeX format; if False, use Pretty format (default: False)
    b : bool
        If True, convert to base units (default: True, only applies to pint quantities)
    
    Returns
    -------
    str
        Formatted string representation
    """
    # Wrap plain numbers in dimensionless units so pint handles formatting
    if not hasattr(q, 'magnitude'):
        q = q * _ureg.dimensionless
    
    P = "L" if L else "P"
    q = q.to_base_units() if b else q
    q = q.to_compact() if c else q
    s = f"{q:.{n}g~{P}}"
    return s


def func_to_latex(f):
    """
    Convert a Python function to its LaTeX representation.
    
    Parameters
    ----------
    f : callable
        The function to convert
    
    Returns
    -------
    str
        LaTeX formula string (without $ delimiters)
    """
    disp = latexify.expression(f, use_math_symbols=True)
    latex_formula = disp._repr_latex_()
    latex_formula = latex_formula.replace('$', '')
    latex_formula = latex_formula.replace('\\displaystyle', '')
    latex_formula = latex_formula.strip()
    latex_formula = convert_subscripts(latex_formula)
    return latex_formula


def format_for_latex(val, n=3):
    """
    Format a value (pint quantity or plain number) for use in LaTeX equations.
    
    Parameters
    ----------
    val : pint.Quantity or number
        The value to format
    n : int
        Number of significant figures (default: 3)
    
    Returns
    -------
    str
        LaTeX-formatted string with pretty scientific notation
    """
    # Handle pint quantities
    if hasattr(val, 'magnitude'):
        val = val.to_base_units()
        mag = val.magnitude
        units = f"{val.units:~L}"  # LaTeX format for units
    else:
        mag = val
        units = ""
    
    # Format the number with pretty scientific notation for LaTeX
    num_str = f"{mag:.{n}g}"
    if 'e' in num_str:
        base, exp = num_str.split('e')
        exp_int = int(exp)
        num_str = f"{base} \\times 10^{{{exp_int}}}"
    
    if units:
        return f"{num_str} \\ {units}"
    return num_str


def equation_parts(func, use_math_symbols=True, **values):
    """
    Generate symbolic, substituted, and numerical forms of an equation.
    
    Parameters with default value of 1 are treated as symbolic modifiers
    (e.g., Delta in Delta*P for ΔP) and are removed from substituted version.
    
    Parameters
    ----------
    func : callable
        The function representing the equation
    use_math_symbols : bool
        If True, convert Greek letter names to symbols (default: True)
    **values : dict
        Variable names and their pint Quantity values
    
    Returns
    -------
    tuple
        (symbolic_latex, substituted_latex, numerical_result)
    
    Example
    -------
    >>> def Q_tube(R, mu, L, P, Delta=1, pi=np.pi):
    ...     return (pi * R**4 / (8 * mu * L)) * Delta * P
    >>> symbolic, substituted, result = equation_parts(
    ...     Q_tube, R=R_pores, mu=mu, L=L_disk, P=dP
    ... )
    >>> print(f"$$ Q = {symbolic} = {substituted} = {fmt(result)} $$")
    """
    # (a) Get symbolic LaTeX
    disp = latexify.expression(func, use_math_symbols=use_math_symbols)
    symbolic_latex = disp._repr_latex_().replace('$', '').replace('\\displaystyle', '').strip()
    symbolic_latex = convert_subscripts(symbolic_latex)
    
    # (c) Calculate numerical result
    result = func(**values)
    
    # Identify symbolic modifiers: parameters with default value of 1
    sig = inspect.signature(func)
    symbolic_modifiers = set()
    for param_name, param in sig.parameters.items():
        if param.default == 1:
            symbolic_modifiers.add(param_name)
    
    # Get exhaustive math symbols mapping from latexify
    math_symbols = {name: f'\\{name}' for name in expression_rules.MATH_SYMBOLS}
    
    # (b) Build substituted version by replacing variable names in the LaTeX
    substituted_latex = symbolic_latex
    
    # First, remove symbolic modifiers (params with default=1) from the LaTeX
    for var_name in symbolic_modifiers:
        if use_math_symbols and var_name in math_symbols:
            pattern = math_symbols[var_name]
            # Remove the symbol and any trailing space or multiplication
            substituted_latex = substituted_latex.replace(pattern + ' ', '')
            substituted_latex = substituted_latex.replace(pattern, '')
        else:
            substituted_latex = substituted_latex.replace(var_name + ' ', '')
            substituted_latex = substituted_latex.replace(var_name, '')
    
    # Replace each variable with its value (skip symbolic modifiers)
    # Sort by length (descending) to replace longer names first, avoiding partial matches
    sorted_vars = sorted(values.items(), key=lambda x: len(x[0]), reverse=True)
    
    # Use placeholders to avoid interference between replacements
    placeholders = {}
    placeholder_id = 0
    
    for var_name, val in sorted_vars:
        if var_name in symbolic_modifiers:
            continue  # Skip symbolic modifiers in substitution
            
        # Format the value with units and pretty notation
        formatted = format_for_latex(val)
        
        # Use \left( \right) for auto-sizing brackets when content has fractions
        if r'\frac' in formatted:
            bracket_open = r'\left('
            bracket_close = r'\right)'
        else:
            bracket_open = '('
            bracket_close = ')'
        
        # Create a unique placeholder
        placeholder = f'___PLACEHOLDER_{placeholder_id}___'
        placeholders[placeholder] = f'{bracket_open}{formatted}{bracket_close}'
        placeholder_id += 1
        
        # Build the LaTeX pattern to match by splitting on underscore
        if '_' in var_name:
            base, subscript = var_name.split('_', 1)
        else:
            base, subscript = var_name, None
        
        # Convert base to Greek symbol if applicable
        if use_math_symbols and base in math_symbols:
            base_pattern = f'\\{base}'
        else:
            base_pattern = base
        
        # Build full pattern with subscript if present
        if subscript:
            if use_math_symbols and subscript in math_symbols:
                pattern = f'{base_pattern}_{{\\{subscript}}}'
            else:
                pattern = f'{base_pattern}_{{{subscript}}}'
        else:
            pattern = base_pattern
        
        # Try to replace the pattern, with fallbacks
        # For single-letter variables, use regex to avoid breaking LaTeX commands
        if len(var_name) == 1 and not subscript:
            # For single letters, match only when clearly standalone
            safe_pattern = r'(?<![\\a-zA-Z])' + re.escape(pattern) + r'(?![a-zA-Z])'
            substituted_latex = re.sub(safe_pattern, placeholder, substituted_latex)
        elif pattern in substituted_latex:
            substituted_latex = substituted_latex.replace(pattern, placeholder)
        elif (mathrm_pattern := r'\mathrm{' + var_name + '}') in substituted_latex:
            substituted_latex = substituted_latex.replace(mathrm_pattern, placeholder)
        else:
            substituted_latex = substituted_latex.replace(var_name, placeholder)
    
    # Replace all placeholders with actual formatted values
    for placeholder, formatted_value in placeholders.items():
        substituted_latex = substituted_latex.replace(placeholder, formatted_value)
    
    return symbolic_latex, substituted_latex, result
