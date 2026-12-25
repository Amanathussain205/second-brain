"""Make small PDFs by hand (no PDF-writing package is installed)."""
def make_pdf(pages, rotate=0):
    """pages: list of [(x, y, size, text)]"""
    objs=["<< /Type /Catalog /Pages 2 0 R >>", None, "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    kids=[]
    for items in pages:
        esc=lambda t:t.replace("\\","\\\\").replace("(","\\(").replace(")","\\)")
        stream="".join(f"BT /F1 {s} Tf {x} {y} Td ({esc(t)}) Tj ET\n" for x,y,s,t in items)
        objs.append(f"<< /Length {len(stream)} >>\nstream\n{stream}endstream"); c=len(objs)
        objs.append(f"<< /Type /Page /Parent 2 0 R /Rotate {rotate} /MediaBox [0 0 595 842] /Resources << /Font << /F1 3 0 R >> >> /Contents {c} 0 R >>"); kids.append(len(objs))
    objs[1]=f"<< /Type /Pages /Count {len(kids)} /Kids [{' '.join(f'{k} 0 R' for k in kids)}] >>"
    out=b"%PDF-1.4\n"; offs=[]
    for i,o in enumerate(objs,1): offs.append(len(out)); out+=f"{i} 0 obj\n{o}\nendobj\n".encode("latin-1")
    x=len(out); out+=f"xref\n0 {len(objs)+1}\n0000000000 65535 f \n".encode()+b"".join(f"{o:010d} 00000 n \n".encode() for o in offs)
    return out+f"trailer << /Size {len(objs)+1} /Root 1 0 R >>\nstartxref\n{x}\n%%EOF".encode()
