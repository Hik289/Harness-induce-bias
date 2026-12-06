"""Rebuild the existing main figure with visible, selectable vector text.

The original raster supplies artwork only. Text pixels and their antialiasing
are removed within the measured text regions, and the same labels are typeset
as native PDF text / SVG <text>. Nothing outside the text mask is modified.
Dependencies: pymupdf, pillow, numpy, scipy, fonttools, brotli.
"""
from pathlib import Path
import base64
import io
import json
import xml.etree.ElementTree as ET
import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from fontTools.ttLib import TTFont
from fontTools.pens.boundsPen import BoundsPen
from fontTools import subset
import fitz

ROOT=Path(__file__).resolve().parent
OUT=ROOT.parent
SOURCE=ROOT/'main_process_original.png'
LABELS=ROOT/'text_runs.json'
FONTDIR=ROOT/'fonts'
SVGNS='http://www.w3.org/2000/svg'
ET.register_namespace('',SVGNS)


def glyph_bounds(font, text):
    glyphset=font.getGlyphSet(); cmap=font.getBestCmap()
    pen=BoundsPen(glyphset); cursor=0.0
    from fontTools.pens.transformPen import TransformPen
    for c in text:
        g=cmap.get(ord(c))
        if g is None: raise ValueError(f'Missing character {c!r}')
        glyphset[g].draw(TransformPen(pen,(1,0,0,1,cursor,0)))
        cursor += font['hmtx'].metrics[g][0]
    return pen.bounds


def clean_artwork(original, labels):
    h,w,_=original.shape
    mask=np.zeros((h,w),bool)
    for l in json.loads((ROOT/'clear_regions.json').read_text()):
        x0,y0,x1,y1=l['box']
        # Measured boxes contain text only; never mask an entire panel.
        crop=original[y0:y1,x0:x1]
        if l['color']=='#ff0000':
            local=(crop[:,:,0]>180)&(crop[:,:,1]<180)&(crop[:,:,2]<180)
        else:
            local=crop.max(axis=2)<210
        mask[y0:y1,x0:x1] |= local
    mask=binary_dilation(mask,iterations=3)
    # Preserve colored arrow/outline pixels that lie next to text antialiasing.
    channel_range=original.max(axis=2).astype(int)-original.min(axis=2).astype(int)
    colored=(channel_range>75)&(original.max(axis=2)>180)&(original.min(axis=2)<180)
    colored[730:766,350:810]=False  # The existing red warning is text.
    mask &= ~colored
    # Black document frames sit immediately beside the Store/Trajectory labels.
    for x0,y0,x1,y1 in [(1053,222,1059,332),(1103,222,1110,332),(1259,246,1265,325),(1354,246,1360,325)]:
        mask[y0:y1,x0:x1]=False
    # Harmonic interpolation continues the original local gradient through
    # letter strokes; all unmasked source pixels remain bit-for-bit unchanged.
    yy,xx=np.where(mask); count=len(xx)
    ids=np.full((h,w),-1,np.int32); ids[yy,xx]=np.arange(count)
    rows=[np.arange(count)]; cols=[np.arange(count)]; vals=[np.full(count,4.0)]
    rhs=np.zeros((count,3),float)
    for dy,dx in [(-1,0),(1,0),(0,-1),(0,1)]:
        yn,xn=yy+dy,xx+dx
        neighbor=ids[yn,xn]
        inside=neighbor>=0
        rows.append(np.where(inside)[0]);cols.append(neighbor[inside]);vals.append(np.full(inside.sum(),-1.0))
        rhs[~inside]+=original[yn[~inside],xn[~inside]]
    matrix=coo_matrix((np.concatenate(vals),(np.concatenate(rows),np.concatenate(cols))),shape=(count,count)).tocsr()
    result=original.copy()
    result[yy,xx]=np.clip(np.rint(spsolve(matrix,rhs)),0,255).astype(np.uint8)
    assert np.array_equal(result[~mask],original[~mask])
    return result,mask


def main():
    labels=json.loads(LABELS.read_text())
    original=np.array(Image.open(SOURCE).convert('RGB'))
    background,mask=clean_artwork(original,labels)
    image=Image.fromarray(background)
    image.save(ROOT/'main_process_artwork.png',optimize=True)
    Image.fromarray(mask.astype('uint8')*255).save(ROOT/'text_mask.png',optimize=True)
    b=io.BytesIO();image.save(b,format='PNG',optimize=True)
    png=b.getvalue(); h,w=mask.shape
    svg=ET.Element(f'{{{SVGNS}}}svg',{'width':str(w),'height':str(h),'viewBox':f'0 0 {w} {h}','role':'img','aria-labelledby':'title desc'})
    ET.SubElement(svg,f'{{{SVGNS}}}title',{'id':'title'}).text='Harness-to-belief instrumentation pipeline'
    ET.SubElement(svg,f'{{{SVGNS}}}desc',{'id':'desc'}).text='Original artwork and layout with visible, selectable vector text. Harness-conditioned recursive belief forecasts, BIWM evidence preparation, and cross-view alignment.'
    defs=ET.SubElement(svg,f'{{{SVGNS}}}defs'); css=ET.SubElement(defs,f'{{{SVGNS}}}style')
    ET.SubElement(svg,f'{{{SVGNS}}}image',{'width':str(w),'height':str(h),'href':'data:image/png;base64,'+base64.b64encode(png).decode()})
    layer=ET.SubElement(svg,f'{{{SVGNS}}}g',{'id':'selectable-text','fill':'#000000','font-kerning':'none','font-variant-ligatures':'none','style':'user-select:text'})
    pdf=fitz.open(); page=pdf.new_page(width=w,height=h)
    page.insert_image(page.rect,stream=png)
    fonts={}; cssrules=[]
    for l in labels:
        family=f"sans{l['weight']}" if l['font']=='sans' else l['font']
        if family in fonts:continue
        name=f'RobotoCondensed-{l["weight"]}.ttf' if l['font']=='sans' else {'mathregular':'STIXGeneral.ttf','mathitalic':'STIXGeneralItalic.ttf','mathbolditalic':'STIXGeneralBolIta.ttf'}[l['font']]
        path=FONTDIR/name
        font=TTFont(path)
        fonts[family]=(font,path)
        page.insert_font(fontname=family,fontfile=str(path))
        # Embed open-licensed fonts so the SVG is portable and remains real text.
        web=TTFont(path);web.flavor='woff2'; wb=io.BytesIO();web.save(wb)
        cssrules.append(f"@font-face{{font-family:'{family}';src:url(data:font/woff2;base64,{base64.b64encode(wb.getvalue()).decode()}) format('woff2');}}")
    css.text='\n'.join(cssrules)
    records=[]
    for l in labels:
        family=f"sans{l['weight']}" if l['font']=='sans' else l['font']
        font,path=fonts[family]
        xmin,ymin,xmax,ymax=glyph_bounds(font,l['text'])
        em=font['head'].unitsPerEm
        x0,y0,x1,y1=l['box']
        size=(y1-y0)*em/(ymax-ymin)
        sx=(x1-x0)/((xmax-xmin)*size/em)
        tx=x0-xmin*size/em*sx; ty=y0+ymax*size/em
        attrs={'x':'0','y':'0','font-family':family,'font-size':f'{size:.7f}','fill':l['color'],'transform':f'translate({tx:.7f} {ty:.7f}) scale({sx:.7f} 1)','data-label-id':l['id']}
        ET.SubElement(layer,f'{{{SVGNS}}}text',attrs).text=l['text']
        color=tuple(int(l['color'][i:i+2],16)/255 for i in (1,3,5))
        page.insert_text((tx,ty),l['text'],fontname=family,fontsize=size,color=color,morph=(fitz.Point(tx,ty),fitz.Matrix(sx,1)))
        records.append({'id':l['id'],'text':l['text'],'box':l['box'],'font':family})
    pdf.set_metadata({'title':'Harness-to-belief instrumentation pipeline','subject':'Original artwork with selectable vector text','creator':'Deterministic vector-text reconstruction'})
    pdf.subset_fonts()
    pdf.save(OUT/'main_process.pdf',garbage=4,deflate=True)
    pdf.close()
    ET.ElementTree(svg).write(OUT/'main_process.svg',encoding='utf-8',xml_declaration=True)
    # Render the same native-text PDF for legacy PNG consumers.
    with fitz.open(OUT/'main_process.pdf') as check:
        pix=check[0].get_pixmap(matrix=fitz.Matrix(1,1),alpha=False)
        pix.save(OUT/'main_process.png')
        (ROOT/'extracted_text.txt').write_text(check[0].get_text(),encoding='utf-8')
        rendered=np.frombuffer(pix.samples,np.uint8).reshape(h,w,3)
        allowed=np.zeros((h,w),bool)
        for region in json.loads((ROOT/'clear_regions.json').read_text())+labels:
            x0,y0,x1,y1=region['box']
            allowed[max(0,y0-4):y1+4,max(0,x0-4):x1+4]=True
        final_changed=int(np.any(rendered!=original,axis=2)[~allowed].sum())
        assert final_changed==0, 'A non-text pixel changed in the final render.'
        # Every visible text run must survive text extraction.
        extracted=check[0].get_text()
        for l in labels:
            assert l['text'] in extracted, f'Not selectable: {l["text"]!r}'
    report={'source_dimensions':[w,h],'visible_text_runs':len(labels),'native_pdf_fonts':len(fonts),'text_mask_pixels':int(mask.sum()),'unchanged_artwork_pixels':int((~mask).sum()),'artwork_pixels_outside_text_mask_changed':0,'all_text_runs_extractable':True,'final_render_pixels_outside_text_regions_changed':final_changed,'final_render_nontext_pixels_verified':int((~allowed).sum()),'labels':records}
    (ROOT/'validation.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='labels'},indent=2))

if __name__=='__main__':main()
