from enum import Enum 
import tkinter as tk
from tkinter import messagebox
import threading
import datetime
import time

class TaskStatus(Enum):
    PENDING = "Pending"
    IN_PROGRESS = "In Progress"
    SUCCESS = "Success"
    FAILED = "Failed"

class TaskType(Enum):
    MOVE = "Move"
    PICK = "Pick"
    PLACE = "Place"
    
class Task:
    def __init__(self, name, target_position, priority=5, task_type=TaskType.MOVE, item=None):
        self.name = name
        self.target_position = target_position
        self.status = TaskStatus.PENDING
        self.priority = priority
        self.task_type = task_type
        self.item = item
        self.completed_time = None

class Item:
    def __init__(self, name, shelf_position, position_on_shelf):
        self.name = name
        self.shelf_position = shelf_position
        self.position_on_shelf = position_on_shelf

class TaskScheduler:
    def __init__(self):
        self.task_list = []
        self.current_task = None
        self.move_func = None
        self.pick_func = None
        self.place_func = None
        self.gui_updater = None
        self.pick_move_done = False
        self.pick_action_done = False
        self.place_move_done = False
        self.place_action_done = False

    def add_task(self, task):
        self.task_list.append(task)
        
        # 如果目前有任務，且新任務優先權更高，則中斷並切換
        if self.current_task and self.current_task.status == TaskStatus.IN_PROGRESS:
            if task.priority < self.current_task.priority:
                print(f"[!]Interrupting {self.current_task.name} for higher priority task {task.name}")
                self.current_task.status = TaskStatus.PENDING
                self.current_task = None
        
        pending_tasks = [t for t in self.task_list if t.status == TaskStatus.PENDING]
        non_pending_tasks = [t for t in self.task_list if t.status != TaskStatus.PENDING]
    
        pending_tasks.sort(key=lambda t: t.priority)
        self.task_list = pending_tasks + non_pending_tasks
        
        if self.gui_updater:
            self.gui_updater()

    def get_next_task(self):
        pending_tasks = [t for t in self.task_list if t.status == TaskStatus.PENDING]
        if pending_tasks:
            return sorted(pending_tasks, key=lambda t: t.priority)[0]  # ✅ 回傳最小 priority
        return None

    def mark_task_done(self, success=True, stage="full"):
        if not self.current_task:
            return

        if self.current_task.task_type == TaskType.PICK:
            if stage == "move":
                self.pick_move_done = success
            elif stage == "pick":
                self.pick_action_done = success

            if self.pick_move_done and self.pick_action_done:
                self.current_task.status = TaskStatus.SUCCESS
                self.current_task = None
                self.pick_move_done = False
                self.pick_action_done = False
                if self.gui_updater:
                    self.gui_updater()
        elif self.current_task.task_type == TaskType.PLACE:
            if stage == "move":
                self.place_move_done = success
                print("get")
            elif stage == "place":
                self.place_action_done = success
    
            if self.place_move_done and self.place_action_done:
                self.current_task.status = TaskStatus.SUCCESS
                self.current_task = None
                self.place_move_done = False
                self.place_action_done = False
                if self.gui_updater:
                    self.gui_updater()
        else:
            self.current_task.status = TaskStatus.SUCCESS if success else TaskStatus.FAILED
            self.current_task.completed_time = datetime.datetime.now() 
            self.current_task = None
            if self.gui_updater:
                self.gui_updater()

    def update(self):
        if self.current_task is None:
            self.current_task = self.get_next_task()
            if self.current_task:
                self.current_task.status = TaskStatus.IN_PROGRESS
                print("Executing:", self.current_task.name)
                if self.gui_updater:
                    self.gui_updater()
                    
                if self.move_func:
                    self.move_func(self.current_task.target_position)
                    
                # PICK 動作階段
                if (self.current_task
                    and self.current_task.task_type == TaskType.PICK
                    and self.pick_move_done
                    and not self.pick_action_done
                ):
                    self.pick_func(pick_target_pos=self.current_task.item.position_on_shelf)
                
                # PLACE 動作階段
                if (self.current_task
                    and self.current_task.task_type == TaskType.PLACE
                    and self.place_move_done
                    and not self.place_action_done):
                    self.place_func()
                
    def is_interrupted(self):
        return self.current_task is None or self.current_task.status != TaskStatus.IN_PROGRESS

    def draw_status(self):
        print("\n=== TASK STATUS ===")
        for task in self.task_list:
            print(f"{task.name}: {task.status.value}")

# 預設任務清單
default_tasks = [
    Task("Deliver to Shelf A(Left)", [-3.8, 2.9]),
    Task("Deliver to Shelf A(Right)", [-3.8, 2.1]),
    Task("Deliver to Shelf B(Left)", [-3.8, 0.4]),
    Task("Deliver to Shelf B(Right)", [-3.8, -0.4]),
    Task("Deliver to Shelf C(Left)", [-3.8, -2.1]),
    Task("Deliver to Shelf C(Right)", [-3.8, -2.9]),
    Task("Deliver to Platform", [0.0, 0.0]),
    Task("Place Item on Platform", [0.0, 0.0])
]

available_items = {
    "Item A": Item("Item A", [-3.8, 2.9], position_on_shelf=[-3.5, 2.5, 0.375]),
    "Item B": Item("Item B", [-3.8, 0.4], position_on_shelf=[-3.5, 0.0, 0.375]),
    "Item C": Item("Item C", [-3.8, -2.1], position_on_shelf=[-3.5, -2.5, 0.375])
}

# 主 GUI 任務排程視窗
def launch_gui(scheduler):
    def on_item_select(*args):
        selected = item_var.get()
        item = available_items.get(selected)
        if item:
            entry_x.delete(0, tk.END)
            entry_y.delete(0, tk.END)
            entry_x.insert(0, str(item.shelf_position[0]))
            entry_y.insert(0, str(item.shelf_position[1]))

    def on_task_type_change():
        is_pick = task_type_var.get() == TaskType.PICK.value
        
        # 顯示/隱藏 Pick widgets
        for widget in pick_widgets:
            widget.grid() if is_pick else widget.grid_remove()
    
        # 顯示/隱藏 Move widgets
        for widget in move_widgets:
            widget.grid_remove() if is_pick else widget.grid()
            
        # 同步目標座標顯示
        if is_pick:
            selected = item_var.get()
            item = available_items.get(selected)
            if item:
                entry_x.delete(0, tk.END)
                entry_y.delete(0, tk.END)
                entry_x.insert(0, str(item.shelf_position[0]))
                entry_y.insert(0, str(item.shelf_position[1]))

    def add_task():
        name = entry_name.get()
        try:
            x = float(entry_x.get())
            y = float(entry_y.get())
            priority = int(entry_priority.get())
        except ValueError:
            messagebox.showerror("Invalid Input", "Coordinates and priority must be numbers.")
            return

        selected_type = TaskType(task_type_var.get())
        item = None
        if selected_type == TaskType.PICK:
            selected_item_name = item_var.get()
            item = available_items.get(selected_item_name)
            if item:
                task = Task(name, item.shelf_position, priority, task_type=TaskType.PICK, item=item)
            else:
                messagebox.showerror("Invalid Item", "Selected item not found.")
                return
        else:
            task = Task(name, [x, y], priority, task_type=TaskType.MOVE)

        scheduler.add_task(task)

        for e in [entry_name, entry_x, entry_y, entry_priority]:
            e.delete(0, tk.END)
        entry_priority.insert(0, "5")
        update_list()

    # def update_list():
        # listbox.delete(0, tk.END)
        # status_order = {
            # TaskStatus.SUCCESS: 0,
            # TaskStatus.FAILED: 1,
            # TaskStatus.IN_PROGRESS: 2,
            # TaskStatus.PENDING: 3
        # }
        # tasks_with_index = list(enumerate(scheduler.task_list))
        # sorted_tasks = sorted(
            # tasks_with_index,
            # key=lambda item: (status_order[item[1].status], item[0])
        # )
        # for _, task in sorted_tasks:
            # item_info = f" → Item:{task.item.name}" if task.item else ""
            # listbox.insert(
                # tk.END,
                # f"{task.name} [{task.task_type.value}]{item_info} (P{task.priority}) [{task.status.value}]"
            # )
    def update_list():
        listbox.delete(0, tk.END)
        status_order = {
            TaskStatus.SUCCESS: 0,
            TaskStatus.FAILED: 1,
            TaskStatus.IN_PROGRESS: 2,
            TaskStatus.PENDING: 3
        }
    
        def sort_key(task):
            base = status_order[task.status]
            if task.status == TaskStatus.PENDING:
                return (base, task.priority)
            elif task.status == TaskStatus.SUCCESS:
                return (base, task.completed_time or datetime.datetime.min)
            else:
                return (base, 999)
    
        sorted_tasks = sorted(scheduler.task_list, key=sort_key)
    
        for task in sorted_tasks:
            item_info = f" → Item:{task.item.name}" if task.item else ""
            listbox.insert(
                tk.END,
                f"{task.name} [{task.task_type.value}]{item_info} (P{task.priority}) [{task.status.value}]"
            )

    def run_scheduler():
        while True:
            scheduler.update()
            if scheduler.gui_updater:
                scheduler.gui_updater()
            time.sleep(1)
    
    root = tk.Tk()
    root.title("Task Assignment GUI")

    def safe_update_gui():
        try:
            root.after(0, update_list)
        except Exception as e:
            print("[GUI 更新錯誤]", e)
    
    scheduler.gui_updater = safe_update_gui

    tk.Label(root, text="Task Type").grid(row=0, column=0)
    task_type_var = tk.StringVar(value=TaskType.MOVE.value)
    tk.Radiobutton(root, text="Move", variable=task_type_var, value=TaskType.MOVE.value, command=on_task_type_change).grid(row=0, column=1)
    tk.Radiobutton(root, text="Pick", variable=task_type_var, value=TaskType.PICK.value, command=on_task_type_change).grid(row=0, column=2)

    tk.Label(root, text="Task Name").grid(row=1, column=0)
    entry_name = tk.Entry(root)
    entry_name.grid(row=1, column=1, columnspan=2)

    # Move 專用：Target X, Y
    tk.Label(root, text="Target X").grid(row=2, column=0)
    entry_x = tk.Entry(root)
    entry_x.grid(row=2, column=1, columnspan=2)

    tk.Label(root, text="Target Y").grid(row=3, column=0)
    entry_y = tk.Entry(root)
    entry_y.grid(row=3, column=1, columnspan=2)

    move_widgets = [
        root.grid_slaves(row=2, column=0)[0], entry_x,
        root.grid_slaves(row=3, column=0)[0], entry_y
    ]
    
    # Pick 專用下拉選單
    tk.Label(root, text="Select Item").grid(row=2, column=0)
    item_var = tk.StringVar()
    item_var.set(list(available_items.keys())[0])
    item_menu = tk.OptionMenu(root, item_var, *available_items.keys(), command=lambda _: on_item_select())
    item_menu.grid(row=2, column=1, columnspan=2)

    pick_widgets = [
        root.grid_slaves(row=2, column=0)[0],
        item_menu
    ]

    tk.Label(root, text="Priority (1~10)").grid(row=4, column=0)
    entry_priority = tk.Entry(root)
    entry_priority.insert(0, "5")
    entry_priority.grid(row=4, column=1, columnspan=2)

    tk.Button(root, text="Add Task", command=add_task).grid(row=6, column=0, columnspan=3, pady=5)
    listbox = tk.Listbox(root, width=60)
    listbox.grid(row=7, column=0, columnspan=3, pady=10)
    tk.Button(root, text="Open Default Tasks Window", command=lambda: launch_default_task_gui(scheduler)).grid(row=8, column=0, columnspan=3, pady=10)

    update_list()
    item_var.trace("w", on_item_select)
    on_task_type_change()
    threading.Thread(target=run_scheduler, daemon=True).start()
    root.mainloop()

# 額外視窗：顯示預設任務（每列2個）
def launch_default_task_gui(scheduler):
    def handle_default_task(task):
        if task.name == "Place Item on Platform":
            scheduler.add_task(Task(
                name=task.name,
                target_position=task.target_position,
                priority=5,
                task_type=TaskType.PLACE  # ✅ 標示為 PLACE 任務
            ))
        else:
            scheduler.add_task(Task(task.name, task.target_position, priority=5))

    top = tk.Toplevel()
    top.title("Default Tasks")

    for i, task in enumerate(default_tasks):
        btn = tk.Button(
            top,
            text=task.name,
            width=20,
            height=2,
            command=lambda t=task: handle_default_task(t)
        )
        row = i // 2
        col = i % 2
        btn.grid(row=row, column=col, padx=5, pady=5)
