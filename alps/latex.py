"""LaTeX rendering helpers for the results report.

Templates live in ``alps/templates`` and use LaTeX-safe Jinja
delimiters: ``<% %>`` blocks, ``<< >>`` variables, ``<# #>`` comments.
"""
import math
import os
import re
import subprocess
from pathlib import Path

import jinja2

TEMPLATES = Path(__file__).resolve().parent / 'templates'

TEX_SPECIALS = {'&': r'\&', '%': r'\%', '$': r'\$', '#': r'\#', '_': r'\_',
                '{': r'\{', '}': r'\}', '~': r'\textasciitilde{}', '^': r'\^{}',
                '\\': r'\textbackslash{}'}


def escape(value):
    return ''.join(TEX_SPECIALS.get(c, c) for c in str(value))


def num(value, digits=4):
    """A number for a table cell: significant digits, with missing, NaN and inf spelled out."""
    if value is None:
        return '--'
    try:
        value = float(value)
    except (TypeError, ValueError):
        return escape(value)
    if math.isnan(value):
        return '--'
    if math.isinf(value):
        return r'$\infty$' if value > 0 else r'$-\infty$'
    if value != 0 and (abs(value) < 1e-3 or abs(value) >= 1e5):
        mantissa, exponent = f'{value:.{digits - 1}e}'.split('e')
        return f'${mantissa}\\times10^{{{int(exponent)}}}$'
    return f'{value:.{digits}g}'


def mnum(value, digits=4):
    """``num`` for use inside math mode: the same text, never wrapped in ``$``
    (``num`` wraps its scientific form, which would nest inside ``$...$``)."""
    out = num(value, digits)
    if out == '--':
        return '\\text{--}'
    return out[1:-1] if out.startswith('$') and out.endswith('$') else out


def fixed(value, digits=2, sign=False):
    """A number at fixed decimals (PSNR in dB), ``--`` when missing."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return '--'
    s = f'{float(value):+.{digits}f}' if sign else f'{float(value):.{digits}f}'
    return s.replace('-', '$-$')


def lam(value):
    """A penalty weight: ``0``, ``0.01``, ``$10^{-5}$``, ``$3\\times10^{-5}$``."""
    value = float(value)
    if value == 0 or 1e-3 <= abs(value) < 1e4:
        return f'{value:g}'
    mantissa, exponent = f'{value:.2e}'.split('e')
    mantissa = f'{float(mantissa):g}'
    exponent = int(exponent)
    return f'$10^{{{exponent}}}$' if mantissa == '1' else f'${mantissa}\\times10^{{{exponent}}}$'


def environment():
    env = jinja2.Environment(
        loader=jinja2.FileSystemLoader(str(TEMPLATES)),
        block_start_string='<%', block_end_string='%>',
        variable_start_string='<<', variable_end_string='>>',
        comment_start_string='<#', comment_end_string='#>',
        trim_blocks=True, lstrip_blocks=True, undefined=jinja2.StrictUndefined)
    env.filters.update(escape=escape, num=num, mnum=mnum, fixed=fixed, lam=lam)
    env.globals.update(zip=zip)
    return env


def render(template, **context):
    return environment().get_template(template).render(**context)


OVERFULL = re.compile(r'^Overfull \\hbox \((\d+(?:\.\d+)?)pt too wide\) (.*)$')


def overfull(log_path, tolerance=1.0):
    """``[(points, where)]`` for every box wider than the text by more than
    ``tolerance`` points: a table or line running into the margin."""
    try:
        lines = Path(log_path).read_text(errors='replace').splitlines()
    except OSError:
        return []
    found = [OVERFULL.match(line) for line in lines]
    return [(float(m.group(1)), m.group(2)) for m in found if m and float(m.group(1)) > tolerance]


def compile_pdf(tex_path, log=print, passes=2):
    """pdflatex ``passes`` times (references; three with a table of contents).
    Returns the PDF path, or None if pdflatex is missing or failed."""
    directory, name = os.path.split(os.path.abspath(tex_path))
    for _ in range(passes):
        try:
            result = subprocess.run(['pdflatex', '-interaction=nonstopmode', '-halt-on-error', name],
                                    cwd=directory, capture_output=True, text=True, errors='replace')
        except FileNotFoundError:
            log('pdflatex is not installed; the .tex is written but not compiled')
            return None
        if result.returncode != 0:
            errors = [line for line in result.stdout.splitlines() if line.startswith('!')]
            log(f'pdflatex failed on {tex_path}: {"; ".join(errors[:3]) or "see its .log"}')
            return None
    for points, where in overfull(os.path.join(directory, name[:-4] + '.log')):
        log(f'warning: {tex_path}: overfull by {points:g}pt {where}')
    return os.path.join(directory, name[:-4] + '.pdf')


def publish(path, tex, pdf=True, log=print, passes=3):
    """Write ``path`` (and, with ``pdf``, its PDF) under a job name of this
    process's own and rename into place, so overlapping builds never share
    LaTeX's aux files and a reader never sees half a file. Returns the PDF's
    path, or None if it was not compiled; a failed build keeps its log as
    ``<stem>.failed.log``."""
    path = Path(path)
    directory, stem = path.parent, f'{path.stem}.{os.getpid()}'
    mine = directory / f'{stem}.tex'
    mine.write_text(tex)
    final = None
    try:
        built = compile_pdf(mine, log=log, passes=passes) if pdf else None
        failed = directory / f'{path.stem}.failed.log'
        if built:
            final = directory / f'{path.stem}.pdf'
            os.replace(built, final)
            os.replace(directory / f'{stem}.log', directory / f'{path.stem}.log')
            if failed.exists():
                failed.unlink()
        elif pdf and (directory / f'{stem}.log').exists():
            os.replace(directory / f'{stem}.log', failed)
            log(f'its log: {failed}')
        os.replace(mine, path)
    finally:
        for ext in ('.tex', '.aux', '.log', '.out', '.toc', '.pdf'):
            leftover = directory / f'{stem}{ext}'
            if leftover.exists():
                leftover.unlink()
    return final
