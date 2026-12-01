"""Convert the final editable Word report into LaTeX without running experiments.
Run from the package root: python code/build_report.py
Compile separately: cd report && tectonic report.tex
"""
from pathlib import Path
import re
from docx import Document
from docx.oxml.ns import qn
from docx.text.paragraph import Paragraph
from docx.table import Table

ROOT=Path(__file__).resolve().parents[1]
REPORT=ROOT/'report'

def esc(s):
    mapping={'≤':r'$\leq$','≥':r'$\geq$','\\':r'\textbackslash{}','{':r'\{','}':r'\}','$':r'\$','&':r'\&','#':r'\#','_':r'\_','%':r'\%','~':r'\textasciitilde{}','^':r'\textasciicircum{}'}
    return ''.join(mapping.get(c,c) for c in s)

def text(s):
    pieces=re.split(r'(https?://[^\s]+)',s)
    out=[]
    for part in pieces:
        if part.startswith(('https://','http://')):
            url=part.rstrip('.,;');out.append(r'\url{'+url+'}'+esc(part[len(url):]))
        else:out.append(esc(part))
    return ''.join(out).replace('\n',r'\\ ')

def main():
    doc=Document(REPORT/'report.docx')
    media=REPORT/'media';media.mkdir(exist_ok=True)
    out=[r'''\documentclass[11pt,a4paper]{article}
\usepackage[margin=18mm,headheight=14pt]{geometry}
\usepackage{fontspec}
\setmainfont{lmroman10-regular.otf}[BoldFont=lmroman10-bold.otf,ItalicFont=lmroman10-italic.otf,BoldItalicFont=lmroman10-bolditalic.otf]
\usepackage{graphicx,booktabs,longtable,array,amsmath,float,adjustbox,fancyhdr}
\usepackage[hidelinks]{hyperref}\urlstyle{same}
\pagestyle{fancy}\fancyhf{}\lhead{CENG 463 Midterm}\rhead{Yiğit Karataş, 330201099}\cfoot{\thepage}
\setlength{\parindent}{0pt}\setlength{\parskip}{3pt}\setlength{\emergencystretch}{3em}
\setlength{\tabcolsep}{3pt}\renewcommand{\arraystretch}{1.06}
\setlength{\textfloatsep}{6pt}\setlength{\intextsep}{6pt}
\hypersetup{pdftitle={CENG 463 Machine Learning Midterm},pdfauthor={Yiğit Karataş}}
\begin{document}\fontsize{10}{12}\selectfont
''']
    image_count=0
    for el in doc.element.body:
        if el.tag==qn('w:p'):
            p=Paragraph(el,doc._body);s=p.text;style=p.style.name
            if el.xpath('.//w:br[@w:type="page"]'):
                out.append(r'\clearpage'+'\n')
                if not s.strip():continue
            drawings=el.xpath('.//a:blip')
            if drawings:
                widths=el.xpath('.//wp:extent')
                pics=[]
                for i,blip in enumerate(drawings):
                    rid=blip.get(qn('r:embed'));part=doc.part.related_parts[rid]
                    image_count+=1;ext={'image/png':'.png','image/jpeg':'.jpg'}.get(part.content_type,'.png')
                    name=f'figure_{image_count:02d}'+ext;(media/name).write_bytes(part.blob)
                    mm=min(174,float(widths[i].get('cx'))/36000) if i<len(widths) else 150
                    pics.append(r'\includegraphics[width='+f'{mm:.2f}'+r'mm]{media/'+name+'}')
                out.append(r'\begin{center}'+'\n'+r'\hspace{2mm}'.join(pics)+'\n'+r'\end{center}\nopagebreak[4]'+'\n')
                continue
            if not s.strip():continue
            if style=='Title':out.append(r'\begin{center}{\Large\bfseries '+text(s)+r'}\end{center}'+'\n')
            elif style=='Subtitle':out.append(r'\begin{center}{\large '+text(s)+r'}\end{center}'+'\n')
            elif s.startswith('Yiğit Karataş'):
                out.append(r'\begin{center}'+text(s)+r'\end{center}'+'\n')
            elif style=='Heading 1':
                title=re.sub(r'^\d+\s+','',s);out.append(r'\section{'+text(title)+'}\n')
            elif style=='Heading 2':out.append(r'\subsection*{'+text(s)+'}\n')
            elif style=='Caption':
                out.append(r'{\small\textbf{'+text(s)+r'}}\par\nopagebreak[4]'+'\n')
            elif s.startswith('python3 -m venv'):
                out.append('\\begin{verbatim}\n'+s+'\n\\end{verbatim}\n')
            else:
                parts=[]
                for run in p.runs:
                    if not run.text:continue
                    r=text(run.text)
                    if run.bold:r=r'\textbf{'+r+'}'
                    if run.italic:r=r'\emph{'+r+'}'
                    parts.append(r)
                out.append((''.join(parts) or text(s))+r'\par'+'\n\n')
        elif el.tag==qn('w:tbl'):
            t=Table(el,doc._body);n=len(t.columns)
            values=[[c.text for c in row.cells] for row in t.rows]
            # Leave space for inter-column padding; retain supplied Word proportions.
            widths=[int(c.width or 1) for c in t.rows[0].cells];total=sum(widths)
            available=174-(n-1)*2*3*25.4/72.27
            spec='@{}'+''.join('p{'+f'{available*w/total:.2f}'+'mm}' for w in widths)+'@{}'
            out.append(r'{\fontsize{10}{11.4}\selectfont\begin{longtable}{'+spec+'}\n'+r'\toprule'+'\n')
            header=' & '.join(r'\textbf{'+text(x)+'}' for x in values[0])+r' \\ \midrule'+'\n'
            out.append(header+r'\endfirsthead'+'\n'+r'\toprule'+'\n'+header+r'\endhead'+'\n')
            for row in values[1:]:out.append(' & '.join(text(x) for x in row)+r' \\'+'\n')
            out.append(r'\bottomrule\end{longtable}}'+'\n')
    out.append(r'\end{document}'+'\n')
    (REPORT/'report.tex').write_text(''.join(out))
    print('Built report/report.tex from the final Word report; extracted',image_count,'images.')

if __name__=='__main__':main()
