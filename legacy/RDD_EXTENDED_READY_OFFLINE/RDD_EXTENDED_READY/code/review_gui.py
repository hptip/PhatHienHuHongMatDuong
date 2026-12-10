"""Offline desktop annotation/review. No GPU, no network. Explicit approval only."""
import argparse,csv,json,tkinter as tk
from tkinter import messagebox
from PIL import Image,ImageTk
from common import *
from prepare import resolve,yolo_boxes
LABELS=['Nứt dọc','Nứt ngang','Nứt chân chim','Ổ gà khô/không rõ','Nắp cống','Vết vá dọc','Vết vá ngang','Vũng nước KHÔNG phải ổ gà','Ổ gà CHỨA NƯỚC']
COLORS=['#3fcfff','#3fcfff','#3fcfff','#3fcfff','#ffc553','#ffc553','#ffc553','#ff534d','#4ce372']
class App:
 def __init__(self,a):
  self.a=a;self.csv=Path(a.csv or (ROOT/'plan/water_review.csv' if a.mode=='water' else ROOT/'inputs/extra.csv'));self.items=list(csv.DictReader(self.csv.open(encoding='utf-8-sig')));require(self.items,'no review candidates');self.fields=list(self.items[0]);self.i=0;self.selected=None;self.start=None;self.boxes=[];self.image_index={}
  if a.images:
   for p in Path(a.images).rglob('*'):
    if p.is_file():self.image_index.setdefault(p.name,[]).append(p)
  self.win=tk.Tk();self.win.title('RDD - Kiểm duyệt nhãn');self.win.geometry('1150x850');self.info=tk.StringVar();tk.Label(self.win,textvariable=self.info,wraplength=1100).pack();self.canvas=tk.Canvas(self.win,width=1000,height=570,bg='#222');self.canvas.pack(fill='both',expand=True);self.canvas.bind('<ButtonPress-1>',self.press);self.canvas.bind('<ButtonRelease-1>',self.release);self.canvas.bind('<Button-3>',self.select)
  self.cls=tk.IntVar(value=8);bar=tk.Frame(self.win);bar.pack();
  for i,s in enumerate(LABELS):tk.Radiobutton(bar,text=f'{i}: {s}',variable=self.cls,value=i).grid(row=i//3,column=i%3,sticky='w')
  bar2=tk.Frame(self.win);bar2.pack(pady=4)
  for text,fn in [('Trước',lambda:self.move(-1)),('Sau (không lưu)',lambda:self.move(1)),('Tiếp mẫu chưa duyệt',self.next_pending),('Đổi lớp box chọn',self.relabel),('Xóa box chọn',self.delete),('Loại ảnh',lambda:self.save(False)),('DUYỆT và lưu',lambda:self.save(True))]:tk.Button(bar2,text=text,command=fn).pack(side='left',padx=3)
  tk.Label(self.win,text='Kéo chuột trái để thêm box. Chuột phải chọn box rồi đổi lớp/xóa. Chỉ duyệt sau khi xác minh TOÀN BỘ hư hỏng và vùng nước; không chắc thì loại ảnh.',wraplength=1100).pack();self.win.update_idletasks();self.next_pending(first=True);self.win.mainloop()
 def path(self,r):
  if self.a.mode=='extra':return resolve(ROOT,r['image'])
  try:p=resolve(Path(self.a.root),r['source_path']);require(sha(p)==r['sha256'],'hash mismatch');return p
  except (FileNotFoundError,RuntimeError):
   for p in self.image_index.get(Path(r['source_path']).name,[]):
    if sha(p)==r['sha256']:return p
   raise FileNotFoundError(r['source_path']+'; use --images extracted IMG folder')
 def load(self):
  r=self.items[self.i];self.selected=None;self.start=None;self.canvas.delete('all')
  try:
   p=self.path(r);im=Image.open(p).convert('RGB');self.w,self.h=im.size;self.scale=min(max(self.canvas.winfo_width(),1000)/self.w,max(self.canvas.winfo_height(),570)/self.h,1.5);self.photo=ImageTk.PhotoImage(im.resize((max(1,int(self.w*self.scale)),max(1,int(self.h*self.scale)))));self.canvas.create_image(0,0,anchor='nw',image=self.photo,tags='image')
   if self.a.mode=='water':self.boxes=json.loads(r['reviewed_boxes_json'] or r['original_boxes_json'])
   else:self.boxes=yolo_boxes(resolve(ROOT,r['label']),self.w,self.h)
   self.loaded=True;self.info.set(f'{self.i+1}/{len(self.items)} | {r["role"]} | {r["approved"] or "chưa duyệt"} | {p.name}');self.draw()
  except Exception as e:self.loaded=False;self.info.set(str(e));messagebox.showerror('Không mở ảnh',str(e))
 def draw(self):
  self.canvas.delete('boxes')
  for j,(c,x,y,X,Y) in enumerate(self.boxes):
   color=COLORS[c];self.canvas.create_rectangle(x*self.scale,y*self.scale,X*self.scale,Y*self.scale,outline=color,width=4 if j==self.selected else 2,tags='boxes');self.canvas.create_text(x*self.scale,y*self.scale,anchor='sw',text=f'{c}: {LABELS[c]}',fill=color,tags='boxes')
 def coords(self,e):return max(0,min(self.w,e.x/self.scale)),max(0,min(self.h,e.y/self.scale))
 def press(self,e):
  if self.loaded:self.start=self.coords(e)
 def release(self,e):
  if not self.loaded or self.start is None:return
  x,y=self.start;X,Y=self.coords(e);self.start=None;x,X=sorted((x,X));y,Y=sorted((y,Y));
  if X-x>=2 and Y-y>=2:self.boxes.append([self.cls.get(),x,y,X,Y]);self.selected=len(self.boxes)-1;self.draw()
 def select(self,e):
  if not self.loaded:return
  x,y=self.coords(e);ids=[i for i,b in enumerate(self.boxes) if b[1]<=x<=b[3] and b[2]<=y<=b[4]];self.selected=min(ids,key=lambda i:(self.boxes[i][3]-self.boxes[i][1])*(self.boxes[i][4]-self.boxes[i][2])) if ids else None;self.draw()
 def relabel(self):
  if self.selected is not None:self.boxes[self.selected][0]=self.cls.get();self.draw()
 def delete(self):
  if self.selected is not None:self.boxes.pop(self.selected);self.selected=None;self.draw()
 def move(self,n):self.i=max(0,min(len(self.items)-1,self.i+n));self.load()
 def next_pending(self,first=False):
  for i in list(range(self.i+(0 if first else 1),len(self.items)))+list(range(0,self.i)):
   if self.items[i]['approved'] not in ('YES','REJECT'):self.i=i;self.load();return
  self.load()
 def save(self,ok):
  if ok and not self.loaded:return
  r=self.items[self.i]
  if ok:
   validate_boxes({'width':self.w,'height':self.h,'boxes':self.boxes})
   if self.a.mode=='water' and not any(b[0] in (3,8) for b in self.boxes):messagebox.showerror('Thiếu nhãn','WaterFilled phải có ít nhất một ổ gà; nếu không chắc, loại ảnh.');return
   if not messagebox.askyesno('Xác nhận','Đã kiểm tra toàn bộ ảnh, mọi hư hỏng thuộc 4 lớp và vùng nước đã được gán đúng?'):return
   if self.a.mode=='water':r['reviewed_boxes_json']=json.dumps(self.boxes)
   else:
    lab=resolve(ROOT,r['label']);lab.write_text(''.join(f'{c} {(x+X)/(2*self.w):.9f} {(y+Y)/(2*self.h):.9f} {(X-x)/self.w:.9f} {(Y-y)/self.h:.9f}\n' for c,x,y,X,Y in self.boxes))
  r['approved']='YES' if ok else 'REJECT';tmp=self.csv.with_suffix('.tmp')
  with tmp.open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=self.fields);w.writeheader();w.writerows(self.items)
  tmp.replace(self.csv);self.next_pending()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['water','extra']);p.add_argument('--csv');p.add_argument('--root',default=str(ROOT));p.add_argument('--images');a=p.parse_args();App(a)
