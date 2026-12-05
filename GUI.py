import threading
import random
import queue
import csv
import tkinter as tk
import tkinter.font as tkfont
from tkinter import ttk, filedialog, messagebox
from pathlib import Path
from PIL import Image, ImageTk

# Algorithm.py is imported in load_models() AFTER the window is shown, so the loading screen
# appears immediately. The trained models come from ai_models.npz (see Models.py).


class NeonGame:
    def __init__(self, root, data):
        self.root=root
        self.models,self.accuracy,self.weights,self.test=data
        self.bg='#09091d'; self.panel='#19132e'; self.cyan='#54efff'; self.pink='#ff65dc'
        self.assets=Path(__file__).parent/'assets'
        self.level=tk.StringVar(value='Easy'); self.size=tk.StringVar(value='8')
        self.density=tk.DoubleVar(value=.15); self.algorithm=tk.StringVar(value='A*')
        self.weighted=tk.BooleanVar(value=True); self.show_cost=tk.BooleanVar(value=True)
        self.speed=tk.StringVar(value='Turbo'); self.show_explored=tk.BooleanVar(value=True); self.show_path=tk.BooleanVar(value=True)
        self.job=None; self.rows=[]; self.rows_key=None; self.rows_info=(20,8); self.maze=[]; self.high=0
        self.start=(0,0); self.goal=(7,7); self.edit_mode=tk.StringVar(value='Off')
        root.title('AI Maze Solver | Neon Quest'); root.geometry('1280x760'); root.minsize(960,620)
        root.configure(bg=self.bg)
        style=ttk.Style(); style.theme_use('clam')
        style.configure('Treeview',background=self.panel,fieldbackground=self.panel,foreground='white',rowheight=36,font=('Segoe UI',11))
        style.configure('Treeview.Heading',background='#44215e',foreground='white',font=('Segoe UI',10,'bold'))
        self.menu()

    def clear(self):
        if self.job is not None: self.root.after_cancel(self.job); self.job=None
        for w in self.root.winfo_children(): w.destroy()
        self.root.unbind('<Key>')

    def menu(self):
        self.clear()
        # Use the supplied artwork as a menu backdrop, with real clickable regions.
        c=tk.Canvas(self.root,bg=self.bg,highlightthickness=0); c.pack(fill='both',expand=True)
        original=Image.open(self.assets/'menu.png')
        actions=[(125,185,self.setup),(190,239,self.compare),(245,292,self.performance),(298,346,self.learning),(352,404,self.settings)]
        def draw(e):
            w,h=e.width,e.height; c.delete('all'); self.menu_image=ImageTk.PhotoImage(original.resize((w,h),Image.Resampling.LANCZOS)); c.create_image(0,0,image=self.menu_image,anchor='nw'); c.create_rectangle(w*.80,h*.025,w*.99,h*.115,fill='#19132e',outline=self.pink); c.create_text(w*.895,h*.07,text=f'High Score: {self.high}',fill='white',font=('Segoe UI',max(9,int(w/100)),'bold'))
            for y1,y2,fn in actions:
                tag=f'button{y1}'; c.create_rectangle(w*.35,h*y1/439,w*.70,h*y2/439,outline='',fill='',tags=tag)
                c.tag_bind(tag,'<Button-1>',lambda e,f=fn:f())
            c.bind('<Button-1>',lambda e: click(e,w,h))
        def click(e,w,h):
            x,y=e.x/w*819,e.y/h*439
            if 285<x<575:
                for a,b,f in actions:
                    if a<y<b: f(); return
            if x<195 and y<60: self.setup()
        c.bind('<Configure>',draw)

    def select_level(self,name,n,d):
        self.level.set(name); self.size.set(str(n)); self.density.set(d)

    def new_game(self):
        # Campaign mazes must be solvable; evaluation mazes may be blocked.
        while True:
            self.maze=create_maze(int(self.size.get()),self.density.get(),random)
            self.start=(0,0); self.goal=(len(self.maze)-1,len(self.maze[0])-1)
            if not self.weighted.get(): self.maze=to_uniform(self.maze)
            if solve(self.maze,'BFS')[0]: break
        self.arena()

    def search(self,maze,a):
        model=self.models[1 if a=='A* + Random Forest' else 0]; weight=self.weights[1 if a.endswith('GA') else 0]
        return solve(maze,a,model,weight,self.start,self.goal) if maze is self.maze else solve(maze,a,model,weight)

    def start_search(self):
        # Start a fresh search without rebuilding the screen or resetting the maze.
        if self.job is not None:
            self.root.after_cancel(self.job)
            self.job = None
        self.robot = self.start
        self.explored = []
        self.path = []
        self.index = 0
        self.moves = 0
        self.cost = 0
        self.paused = False
        self.status = 'Searching...'
        self.result = self.search(self.maze, self.algorithm.get())
        path, nodes, cost, ms = self.result
        # Build the visible solution path incrementally during animation.
        # Do not preload the complete path: step() appends each path cell.
        self.path = []
        self.frames = ([('explore', p) for p in nodes]
                       + [('path', p) for p in path]
                       + [('move', p) for p in path])
        if not path:
            self.status = 'No path found'
        self.paint()

    def step(self):
        if self.result is None: self.start_search()
        if self.index>=len(self.frames): return
        kind,p=self.frames[self.index]; self.index+=1
        if kind=='explore': self.explored.append(p)
        elif kind=='path': self.path.append(p)
        else:
            if self.robot!=p: self.moves+=1
            self.robot=p
        path,nodes,cost,ms=self.result
        if self.index == len(self.frames):
            message = 'GOAL REACHED!' if path else 'NO PATH'
        else:
            message = 'Searching...'
        self.set_status(message)

    def run(self): self.start_search(); self.tick()
    def pause(self):
        self.paused=not self.paused
        if not self.paused and self.job is None: self.tick()

    def move(self,e):
        if self.result is not None: return
        directions={'Up':(-1,0),'Down':(1,0),'Left':(0,-1),'Right':(0,1)}
        if e.keysym not in directions: return
        dr,dc=directions[e.keysym]; p=(self.robot[0]+dr,self.robot[1]+dc)
        if p not in list(neighbors(self.maze,self.robot)): return
        if self.robot==self.goal: return
        self.robot=p; self.moves+=1; self.cost+=self.maze[p[0]][p[1]]; self.status=f'Cost: {self.cost}'; self.draw()
        if p==self.goal:
            best=solve(self.maze,'UCS',start=self.start,goal=self.goal)[2]; score=round(1000*best/self.cost); self.high=max(self.high,score); self.status=f'VICTORY! Score: {score}'; self.draw()

    def export(self):
        from tkinter import filedialog
        p=filedialog.asksaveasfilename(defaultextension='.csv',filetypes=[('CSV','*.csv')])
        if p:
            with open(p,'w',newline='',encoding='utf-8-sig') as f:
                w=csv.writer(f); w.writerow(['Algorithm','Cost','Nodes','Time ms','Success','ML accuracy']); w.writerows(self.rows)

# Custom canvas UI: all controls share one proportional coordinate system.
    def page(self, renderer):
        self.clear(); self.surface=tk.Canvas(self.root,bg='#09091d',highlightthickness=0); self.surface.pack(fill='both',expand=True)
        self.popup=None; self.renderer=renderer; self.surface.bind('<Configure>',lambda e:self.paint()); self.surface.bind('<Button-1>',self.click)
        self.root.update_idletasks(); self.paint()
    def paint(self):
        c=self.surface; c.delete('all'); self.hits=[]
        self.scale=min(c.winfo_width()/1280,c.winfo_height()/720); self.ox=(c.winfo_width()-1280*self.scale)/2; self.oy=(c.winfo_height()-720*self.scale)/2
        self.renderer()
        if self.popup: self.popup_view()
    def xy(self,x,y): return self.ox+x*self.scale,self.oy+y*self.scale
    def rect(self,x,y,w,h,fill='#17132e',edge='#8252bb',width=1):
        a,b=self.xy(x,y); d,e=self.xy(x+w,y+h); self.surface.create_rectangle(a,b,d,e,fill=fill,outline=edge,width=max(1,width*self.scale))
    def txt(self,x,y,t,size=18,color='#f4edff',anchor='center'):
        self.surface.create_text(*self.xy(x,y),text=t,fill=color,font=('Segoe UI',max(8,int(size*self.scale)),'bold'),anchor=anchor)
    def panelbox(self,x,y,w,h,title):
        self.rect(x,y,w,h,'#131027','#a45bdb',2); self.txt(x+18,y+30,title,20,anchor='w'); self.rect(x+12,y+55,w-24,1,'#68428e','')
    def btn(self,x,y,w,h,t,fn,active=False):
        self.rect(x,y,w,h,'#542078' if active else '#201637','#ff71f0' if active else '#9564ce',2)
        # Fit every button label inside its rectangle instead of letting long text overflow.
        available = max(12, (w-18) * self.scale)
        font_size = max(8, int(15 * self.scale))
        font = tkfont.Font(family='Segoe UI', size=font_size, weight='bold')
        while font_size > 8 and font.measure(t) > available:
            font_size -= 1
            font.configure(size=font_size)
        self.surface.create_text(*self.xy(x+w/2,y+h/2),text=t,fill='#f4edff',font=font,anchor='center')
        self.hits.append((x,y,x+w,y+h,fn))
    def click(self,e):
        x=(e.x-self.ox)/self.scale; y=(e.y-self.oy)/self.scale
        for a,b,c,d,f in reversed(self.hits):
            if a<=x<=c and b<=y<=d:
                f()
                return
        if self.renderer == self.arena_view and self.edit_mode.get() != 'Off' and not self.popup:
            ox, oy, cell = self.grid_origin
            col, row = int((x-ox)//cell), int((y-oy)//cell)
            if 0 <= row < len(self.maze) and 0 <= col < len(self.maze[0]):
                point = (row, col)
                mode = self.edit_mode.get()
                if mode == 'Set Start' and point != self.goal:
                    self.start = point
                    self.maze[row][col] = max(1, self.maze[row][col])
                elif mode == 'Set Goal' and point != self.start:
                    self.goal = point
                    self.maze[row][col] = max(1, self.maze[row][col])
                elif mode == 'Toggle Wall' and point not in (self.start, self.goal):
                    # Click a floor cell to add a wall; click a wall to remove it.
                    self.maze[row][col] = 1 if self.maze[row][col] == 0 else 0
                else:
                    return
                # Stop any old animation so it cannot overwrite the edited maze.
                if self.job is not None:
                    self.root.after_cancel(self.job)
                    self.job = None
                self.robot = self.start
                self.result = None
                self.explored, self.path, self.frames = [], [], []
                self.index = self.moves = self.cost = 0
                self.paused = False
                self.status = 'Maze updated'
                self.paint()
    def change(self,var,val): var.set(val); self.paint()
    def cycle(self,var,values):
        self.popup=(var,values); self.paint()
    def popup_view(self):
        var,values=self.popup
        self.hits=[]
        self.rect(380,95,520,530,'#100c24','#ff65dc',3)
        self.txt(640,125,'Choose an option',22)
        for i,v in enumerate(values):
            self.btn(410,155+i*57,460,49,v,lambda v=v:self.pick(var,v),var.get()==v)
        self.btn(410,570,460,42,'Cancel',self.close_popup)
    def close_popup(self): self.popup=None; self.paint()
    def pick(self,var,v): self.popup=None; self.change(var,v)
    def settings(self): self.page(self.settings_view)
    def settings_view(self):
        self.titlebar('Settings'); self.panelbox(300,110,680,500,'Game preferences')
        self.btn(350,200,580,60,'Speed: '+self.speed.get()+'  ▾',lambda:self.cycle(self.speed,['Slow','Normal','Fast','Turbo','Instant']))
        self.btn(350,280,580,60,'Show costs: '+str(self.show_cost.get()),lambda:self.change(self.show_cost,not self.show_cost.get()))
        self.btn(350,360,580,60,'Show explored: '+str(self.show_explored.get()),lambda:self.change(self.show_explored,not self.show_explored.get()))
        self.btn(350,440,580,60,'Show path: '+str(self.show_path.get()),lambda:self.change(self.show_path,not self.show_path.get()))
        self.btn(350,520,580,50,'Back',self.menu)
    def performance(self): self.evaluate(self.performance_view)
    def performance_view(self):
        self.titlebar('Performance Analysis'); self.panelbox(30,90,1220,550,'Mean explored nodes / mean search time (ms)')
        if not self.rows: self.txt(640,350,'Evaluating test mazes…',22); return
        maximum=max(float(r[2]) for r in self.rows) or 1
        for i,r in enumerate(self.rows):
            y=170+i*62; self.txt(50,y,r[0],15,anchor='w'); self.rect(360,y-13,650*float(r[2])/maximum,26,'#087e99','#54efff'); self.txt(1030,y,str(r[2])+' / '+str(r[3]),15,anchor='w')
        self.btn(30,650,180,50,'Back',self.menu); self.btn(950,650,300,50,'Compare Algorithms',self.compare)

    def titlebar(self,t):
        self.btn(24,20,100,44,'Home',self.menu); self.txt(640,42,t,28,'#e9baff'); self.txt(1250,42,f'High Score: {self.high}',15,anchor='e')
    def setup(self): self.page(self.setup_view)
    def setup_view(self):
        self.titlebar('Game Setup'); self.panelbox(24,90,390,535,'Maze Settings'); self.panelbox(430,90,430,535,'Select Algorithm'); self.panelbox(876,90,380,535,'AI & Optimization')
        self.txt(48,178,'Maze Size',17,anchor='w'); self.btn(215,155,175,46,self.size.get()+' × '+self.size.get()+'  ▾',lambda:self.cycle(self.size,['5','8','10','12','15','16','20']))
        self.txt(48,232,'Difficulty Level',17,anchor='w')
        for i,(name,n,d) in enumerate([('Easy',8,.15),('Medium',15,.23),('Hard',20,.32)]): self.btn(46+i*119,255,108,58,name,lambda a=name,b=n,c=d:(self.select_level(a,b,c),self.paint()),self.level.get()==name)
        self.txt(48,353,'Obstacles',17,anchor='w'); self.btn(48,378,75,44,'−',lambda:self.change(self.density,max(0,self.density.get()-.05))); self.txt(218,400,f'{self.density.get():.0%}',20); self.btn(310,378,75,44,'+',lambda:self.change(self.density,min(.45,self.density.get()+.05)))
        self.txt(48,465,'Movement Cost',17,anchor='w'); self.btn(48,490,162,48,'Uniform (1)',lambda:self.change(self.weighted,False),not self.weighted.get()); self.btn(222,490,162,48,'Weighted (1–5)',lambda:self.change(self.weighted,True),self.weighted.get())
        for i,a in enumerate(ALGORITHMS): self.btn(450,160+i*61,390,49,a,lambda a=a:self.change(self.algorithm,a),self.algorithm.get()==a)
        self.txt(900,180,'Machine Learning',17,anchor='w'); self.txt(900,215,'Decision Tree / Random Forest',14,'#54efff',anchor='w'); self.txt(900,265,'Optimization',17,anchor='w'); self.txt(900,300,'Hill Climbing / Genetic Algorithm',13,'#54efff',anchor='w'); self.txt(900,355,'Animation Speed',17,anchor='w'); self.btn(900,380,330,50,self.speed.get()+'  ▾',lambda:self.cycle(self.speed,['Slow','Normal','Fast','Turbo','Instant'])); self.txt(900,490,'Goal: find a valid low-cost path.',14,anchor='w')
        self.btn(24,650,140,48,'Back',self.menu); self.btn(930,640,326,60,'▶ Start Game',self.new_game,True)
    def arena(self):
        self.robot=self.start; self.explored=[]; self.path=[]; self.frames=[]; self.index=0; self.paused=False; self.moves=0; self.cost=0; self.result=None; self.status='Ready'; self.page(self.arena_view); self.root.bind('<Key>',self.move)
    def arena_view(self):
        self.titlebar('AI Maze Solver  /  '+self.level.get()); self.panelbox(20,85,245,545,'Algorithm'); self.panelbox(280,85,720,545,'Maze Arena'); self.panelbox(1015,85,245,545,'Live Statistics')
        self.btn(32,150,220,48,self.algorithm.get(),lambda:self.cycle(self.algorithm,ALGORITHMS)); self.btn(32,210,220,44,'Speed: '+self.speed.get(),lambda:self.cycle(self.speed,['Slow','Normal','Fast','Turbo','Instant'])); self.txt(42,290,'Legend',20,anchor='w')
        for i,(t,col) in enumerate([('Robot / Start','#54efff'),('Flag / Goal','#f8dc70'),('Wall','#8589b4'),('Explored cell','#087e99'),('Solution path','#ff65dc')]): self.rect(40,320+i*40,20,20,col,col); self.txt(72,330+i*40,t,14,anchor='w')
        self.btn(32,505,220,40,'Maze Editor: '+self.edit_mode.get()+'  ▾',lambda:self.cycle(self.edit_mode,['Off','Set Start','Set Goal','Toggle Wall']))
        self.btn(32,555,220,40,'Generate Maze',self.new_game)
        n=len(self.maze); s=min(450/n,680/n); ox=640-n*s/2; oy=385-n*s/2
        self.grid_origin=(ox,oy,s)
        def center(p): return ox+(p[1]+.5)*s,oy+(p[0]+.5)*s
        explored=set(self.explored) if self.show_explored.get() else set()
        for r,row in enumerate(self.maze):
            for k,v in enumerate(row):
                x,y=center((r,k)); lit=(r,k) in explored; self.rect(x-s/2+1,y-s/2+1,s-2,s-2,'#087e99' if lit else '#11182d' if v else '#8589b4','#54efff' if lit else '#424969' if v else '#b9bde0')
                if v and self.show_cost.get(): self.txt(x,y,str(v),min(14,s*.30),'#b7d3e7')
        if self.show_path.get() and len(self.path)>1:
            # Draw one segment per neighboring pair to avoid accidental
            # straight-line connections across the maze.
            for first, second in zip(self.path, self.path[1:]):
                if abs(first[0]-second[0]) + abs(first[1]-second[1]) != 1:
                    continue
                x1,y1=self.xy(*center(first)); x2,y2=self.xy(*center(second))
                for width,col in [(8,'#822369'),(4,'#ff65dc'),(1.5,'white')]:
                    self.surface.create_line(x1,y1,x2,y2,fill=col,width=width*self.scale,capstyle='round')
        if not hasattr(self,'sprite_cache'): self.sprite_cache={}
        # Draw one robot only: it starts at Start and moves along the solution.
        # The goal remains marked by the flag sprite.
        sprites=[('flag_sprite.png',self.goal), ('robot_sprite.png',self.robot)]
        for name,p in sprites:
            key=(name,max(1,int(s*self.scale)))
            if key not in self.sprite_cache:
                im=Image.open(self.assets/name).convert('RGBA'); im.thumbnail((key[1],)*2,Image.Resampling.LANCZOS); self.sprite_cache[key]=ImageTk.PhotoImage(im)
            self.surface.create_image(*self.xy(*center(p)),image=self.sprite_cache[key])
        result=self.result; vals=[('Moves',self.moves),('Explored',len(self.explored)),('Path cost',result[2] if result else self.cost),('Time (ms)',f'{result[3]:.3f}' if result else '—')]
        for i,(t,v) in enumerate(vals): self.txt(1030,170+i*50,t,14,anchor='w'); self.txt(1245,170+i*50,str(v),15,'#54efff',anchor='e')
        self.txt(1137,390,self.status,13,'#e9baff'); self.btn(1027,425,220,42,'Explored: '+('ON' if self.show_explored.get() else 'OFF'),lambda:self.change(self.show_explored,not self.show_explored.get())); self.btn(1027,478,220,42,'Path: '+('ON' if self.show_path.get() else 'OFF'),lambda:self.change(self.show_path,not self.show_path.get())); self.btn(1027,550,220,48,'Compare Algorithms',self.compare,True)
        for x,w,t,f in [(20,200,'Step by Step',self.step),(235,330,'▶ Solve Automatically',self.run),(580,190,'Pause / Resume',self.pause),(785,180,'Reset',self.arena),(980,280,'Show / Hide Cost',lambda:self.change(self.show_cost,not self.show_cost.get()))]: self.btn(x,650,w,50,t,f,t.startswith('▶'))
    def draw(self):
        if not getattr(self,'batch',False): self.paint()
    def set_status(self,text):
        self.status=text
        if not getattr(self,'batch',False): self.paint()
    def tick(self):
        self.job=None
        if self.paused or self.index>=len(self.frames): return
        speed=self.speed.get()
        count={'Slow':1,'Normal':1,'Fast':8,'Turbo':64,'Instant':len(self.frames)}[speed]
        self.batch=True
        for _ in range(min(count,len(self.frames)-self.index)): self.step()
        self.batch=False; self.paint()
        if self.index<len(self.frames): self.job=self.root.after({'Slow':300,'Normal':90,'Fast':10,'Turbo':1,'Instant':0}[speed],self.tick)
    def compare(self): self.evaluate(self.compare_view)
    def evaluate(self,view):
        weighted=self.weighted.get(); size=int(self.size.get()); density=round(self.density.get(),2)
        key=(weighted,size,density)
        if self.rows and self.rows_key!=key: self.rows=[]
        self.page(view)
        if self.rows or getattr(self,'evaluating',False): return
        self.evaluating=True; q=queue.Queue()
        mazes=evaluation_group(size,density) if weighted else [to_uniform(m) for m in evaluation_group(size,density)]
        def work():
            rows=[]
            try:
                for a in ALGORITHMS:
                    results=[self.search(m,a) for m in mazes]; costs=[r[2] for r in results if r[0]]; acc=f'{self.accuracy[0]:.1%}' if a.endswith('Decision Tree') else f'{self.accuracy[1]:.1%}' if a.endswith('Random Forest') else '—'; rows.append((a,round(sum(costs)/len(costs),2) if costs else '—',round(sum(len(r[1]) for r in results)/len(results),2),round(sum(r[3] for r in results)/len(results),3),f'{len(costs)/len(results):.1%}',acc))
                q.put(rows)
            except Exception as exc: q.put(exc)
        def poll():
            if q.empty(): self.root.after(60,poll); return
            self.evaluating=False; result=q.get()
            if isinstance(result,Exception):
                from tkinter import messagebox
                messagebox.showerror('Evaluation',str(result)); return
            self.rows=result; self.rows_key=key; self.rows_info=(len(mazes),size)
            if getattr(self,'renderer',None) in (self.compare_view,self.performance_view): self.paint()
        threading.Thread(target=work,daemon=True).start(); poll()
    def compare_view(self):
        self.titlebar('Algorithm Comparison'); self.panelbox(24,90,880,535,'Evaluation Results'); self.panelbox(920,90,336,535,'Results Summary')
        xs=[45,330,445,555,665,790]; heads=['Algorithm','Cost','Nodes','Time ms','Success','ML accuracy']
        for x,t in zip(xs,heads): self.txt(x,170,t,13,anchor='w')
        for i,row in enumerate(self.rows):
            self.rect(38,195+i*54,850,48,'#211735' if i%2==0 else '#151129','#493363')
            for x,v in zip(xs,row): self.txt(x,219+i*54,str(v),13,anchor='w')
        self.txt(938,180,f'{self.rows_info[0]} unseen {self.rows_info[1]}×{self.rows_info[1]} mazes',17,anchor='w'); self.txt(938,235,'Decision Tree: '+f'{self.accuracy[0]:.1%}',15,anchor='w'); self.txt(938,275,'Random Forest: '+f'{self.accuracy[1]:.1%}',15,anchor='w'); self.txt(938,330,'HC weight: '+str(self.weights[0]),15,anchor='w'); self.txt(938,370,'GA weight: '+str(self.weights[1]),15,anchor='w'); self.txt(938,440,'Cost: successful runs only',13,anchor='w')
        self.btn(24,650,180,50,'Back',self.arena if self.maze else self.setup); self.btn(460,650,250,50,'Export Results',self.export); self.btn(970,650,286,50,'Play Again',self.setup,True)
    def learning(self): self.page(self.learning_view)
    def learning_view(self):
        self.titlebar('Learning & AI Models'); self.panelbox(180,120,920,460,'Model evaluation');
        for i,t in enumerate([f'Decision Tree accuracy: {self.accuracy[0]:.1%}',f'Random Forest accuracy: {self.accuracy[1]:.1%}',f'Greedy baseline accuracy: {self.accuracy[2]:.1%}',f'Hill Climbing weight: {self.weights[0]}',f'Genetic Algorithm weight: {self.weights[1]}']): self.txt(640,215+i*68,t,23,'#54efff')


if __name__ == '__main__':
    root = tk.Tk()
    root.title('AI Maze Solver')
    root.geometry('600x220')
    root.configure(bg='#09091d')
    label = tk.Label(root, text='Loading AI models...', bg='#09091d',
                     fg='#e9baff', font=('Segoe UI', 20))
    label.pack(expand=True)
    result = queue.Queue()

    def load_models():
        try:
            import Algorithm
            globals().update({name: getattr(Algorithm, name) for name in (
                'ALGORITHMS', 'create_maze', 'neighbors', 'solve', 'to_uniform', 'evaluation_group')})
            result.put(Algorithm.get_models(Path(__file__).with_name('ai_models.npz')))
        except Exception as error:
            result.put(error)

    def show_game():
        if result.empty():
            root.after(60, show_game)
            return
        data = result.get()
        if isinstance(data, Exception):
            label.config(text=str(data))
        else:
            label.destroy()
            NeonGame(root, data)

    threading.Thread(target=load_models, daemon=True).start()
    show_game()
    root.mainloop()
