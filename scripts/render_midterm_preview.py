"""Portable raster preview of the generated PPTX; not a PowerPoint-native renderer."""
import io,sys
from pathlib import Path
sys.path.insert(0,str(Path('outputs/presentation_deps').resolve()))
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE
from PIL import Image,ImageDraw,ImageFont

def main():
    root=Path(__file__).resolve().parents[1];prs=Presentation(root/'slides/Package_GenAI_Midterm.pptx')
    scale=1280/prs.slide_width;out=root/'outputs/midterm/slide_previews';out.mkdir(parents=True,exist_ok=True)
    pages=[];issues=[]
    def color(c,default):
        try:return '#'+str(c.rgb)
        except Exception:return default
    for no,slide in enumerate(prs.slides,1):
        im=Image.new('RGB',(1280,720),'#142536');d=ImageDraw.Draw(im)
        def textbox(tf,x,y,w,h,default_size=24,pad=3):
            yy=y+pad
            for p in tf.paragraphs:
                size=p.font.size.pt if p.font.size else default_size
                # 96 screen px per slide inch; 72 typographic points per inch.
                pixels=max(8,round(size*1280/13.333/72))
                font=ImageFont.truetype('C:/Windows/Fonts/arialbd.ttf' if p.font.bold else 'C:/Windows/Fonts/arial.ttf',pixels)
                fill=color(p.font.color,'#F6F8FB');lines=[];current=''
                for word in p.text.split():
                    candidate=(current+' '+word).strip()
                    if current and d.textlength(candidate,font=font)>w-2*pad:lines.append(current);current=word
                    else:current=candidate
                if current:lines.append(current)
                for line in lines:
                    d.text((x+pad,yy),line,font=font,fill=fill);yy+=pixels*1.18
                yy+=(p.space_after.pt*1280/13.333/72 if p.space_after else 0)
            if yy>y+h+8:issues.append(f'Slide {no}: possible text overflow at {round(x)},{round(y)}')
        for s in slide.shapes:
            x,y,w,h=[round(v*scale) for v in [s.left,s.top,s.width,s.height]]
            if s.shape_type==MSO_SHAPE_TYPE.PICTURE:
                pic=Image.open(io.BytesIO(s.image.blob)).convert('RGB').resize((w,h),Image.Resampling.LANCZOS);im.paste(pic,(x,y))
            elif s.has_table:
                t=s.table;yy=y
                for row in t.rows:
                    rh=round(row.height*scale);xx=x
                    for cell,col in zip(row.cells,t.columns):
                        cw=round(col.width*scale);d.rectangle((xx,yy,xx+cw,yy+rh),fill=color(cell.fill.fore_color,'#1D3447'),outline='#142536')
                        textbox(cell.text_frame,xx+5,yy+4,cw-10,rh-8,17,3);xx+=cw
                    yy+=rh
            elif s.has_text_frame:textbox(s.text_frame,x,y,w,h)
        im.save(out/f'slide_{no:02d}.png');pages.append(im)
    pages[0].save(root/'slides/Package_GenAI_Midterm_preview.pdf',save_all=True,append_images=pages[1:],resolution=110)
    thumbs=Image.new('RGB',(1280,((len(pages)+3)//4)*180),'#dbe2e9')
    for i,page in enumerate(pages):thumbs.paste(page.resize((320,180)),(i%4*320,i//4*180))
    thumbs.save(out/'montage.jpg')
    (out/'layout_check.txt').write_text('\n'.join(issues) or 'No preview text overflows detected.')
    print('\n'.join(issues) or 'No preview text overflows detected.')
    print('Saved portable PDF preview; native PowerPoint rendering was unavailable.')

if __name__=='__main__':main()
