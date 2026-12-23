"""Render the two original PDF crops for the report with page numbers and units."""
from PIL import Image,ImageDraw,ImageFont
import pypdfium2 as pdf
from scripts.filing_sources_v5 import OUT, ROOT


def main():
    data = [(1223311586, '2025-04-26', '首次披露', '14,860,265,752.48', '#006B5F'),
            (1225273125, '2026-04-30', '更正后', '4,416,313,048.41', '#A2401A')]
    board=Image.new('RGB',(1490,1280),'#F4F7F9')
    dr=ImageDraw.Draw(board)
    def label(pos,text,size,fill='#152D41',bold=False):
        file='msyhbd.ttc' if bold else 'msyh.ttc'
        dr.text(pos,text,font=ImageFont.truetype('C:/Windows/Fonts/'+file,size),fill=fill)
    label((52,25),'五粮液   /   2025 年一季度归母净利润',44,bold=True)
    label((53,94),'原公告合并利润表截取，金额单位为元。方框标出本期归母净利润。',26)
    for j,(doc,date,name,amt,color) in enumerate(data):
        y=156+510*j
        with pdf.PdfDocument(ROOT/'pdf'/f'{doc}.pdf') as d:
            page=d[6]
            t=page.get_textpage()
            idx,n=t.search(amt).get_next()
            x0,y0,_,y1=t.get_charbox(idx)
            x1=t.get_charbox(idx+n-1)[2]
            top=t.get_charbox(t.search('五、净利润').get_next()[0])[3]+(3 if j else 6)
            bottom=t.get_charbox(t.search('少数股东损益').get_next()[0])[1]-9
            scale=3
            im=page.render(scale=scale,crop=(42,bottom,42,page.get_height()-top)).to_pil().convert('RGB')
            ImageDraw.Draw(im).rectangle(((x0-42-7)*scale,(top-y1-5)*scale,
                                         (x1-42+7)*scale,(top-y0+4)*scale),outline=color,width=4)
            w=1386
            im=im.resize((w,int(w*im.height/im.width)),Image.Resampling.LANCZOS)
            label((52,y),date+'    '+name,31,color,True)
            label((995,y+3),f'巨潮资讯  {doc}    PDF 第 7 页',23)
            board.paste(im,(52,y+62))
    label((52,1189),'V4 矩阵给 2025 年 4 月 28 日填入了 2026 年才公布的更正值。',29,bold=True)
    board.save(OUT/'五粮液原文核对.png')


if __name__=='__main__':
    main()
