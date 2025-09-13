import time
import threading
import tkinter as tk
from tkinter import ttk, messagebox
from datetime import datetime, timedelta
import json
import os
import platform

class 拍照提醒器:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("拍照提醒器")
        self.root.geometry("400x350")
        self.root.resizable(False, False)
        
        # 设置窗口图标和样式
        self.root.configure(bg='#f0f0f0')
        
        # 运行状态
        self.is_running = False
        self.reminder_thread = None
        self.interval_minutes = 15
        
        # 创建界面
        self.create_widgets()
        
        # 加载设置
        self.load_settings()
        
    def create_widgets(self):
        """创建界面组件"""
        # 标题
        title_label = tk.Label(
            self.root, 
            text="📸 拍照提醒器", 
            font=("微软雅黑", 16, "bold"),
            bg='#f0f0f0',
            fg='#333333'
        )
        title_label.pack(pady=20)
        
        # 状态显示
        self.status_label = tk.Label(
            self.root,
            text="状态: 已停止",
            font=("微软雅黑", 12),
            bg='#f0f0f0',
            fg='#666666'
        )
        self.status_label.pack(pady=10)
        
        # 下次提醒时间显示
        self.next_reminder_label = tk.Label(
            self.root,
            text="下次提醒: --:--",
            font=tk.END,
            bg='#f0f0f0',
            fg='#888888'
        )
        self.next_reminder_label.pack(pady=5)
        
        # 间隔时间设置
        interval_frame = tk.Frame(self.root, bg='#f0f0f0')
        interval_frame.pack(pady=15)
        
        tk.Label(
            interval_frame,
            text="提醒间隔(分钟):",
            font=("微软雅黑", 10),
            bg='#f0f0f0'
        ).pack(side=tk.LEFT)
        
        self.interval_var = tk.StringVar(value=str(self.interval_minutes))
        interval_spinbox = ttk.Spinbox(
            interval_frame,
            from_=1,
            to=60,
            width=10,
            textvariable=self.interval_var,
            command=self.update_interval
        )
        interval_spinbox.pack(side=tk.LEFT, padx=(10, 0))
        
        # 控制按钮
        button_frame = tk.Frame(self.root, bg='#f0f0f0')
        button_frame.pack(pady=20)
        
        self.start_button = tk.Button(
            button_frame,
            text="开始提醒",
            command=self.start_reminder,
            font=("微软雅黑", 12),
            bg='#4CAF50',
            fg='white',
            relief=tk.FLAT,
            padx=20,
            pady=8
        )
        self.start_button.pack(side=tk.LEFT, padx=(0, 10))
        
        self.stop_button = tk.Button(
            button_frame,
            text="停止提醒",
            command=self.stop_reminder,
            font=("微软雅黑", 12),
            bg='#f44336',
            fg='white',
            relief=tk.FLAT,
            padx=20,
            pady=8,
            state=tk.DISABLED
        )
        self.stop_button.pack(side=tk.LEFT)
        
        # 声音测试按钮
        sound_frame = tk.Frame(self.root, bg='#f0f0f0')
        sound_frame.pack(pady=10)
        
        test_button = tk.Button(
            sound_frame,
            text="测试声音",
            command=self.test_sound,
            font=("微软雅黑", 10),
            bg='#2196F3',
            fg='white',
            relief=tk.FLAT,
            padx=15,
            pady=5
        )
        test_button.pack(side=tk.LEFT, padx=(0, 10))
        
        # 立即提醒按钮
        immediate_button = tk.Button(
            sound_frame,
            text="立即提醒",
            command=self.immediate_reminder,
            font=("微软雅黑", 10),
            bg='#FF9800',
            fg='white',
            relief=tk.FLAT,
            padx=15,
            pady=5
        )
        immediate_button.pack(side=tk.LEFT)
        
        # 日志显示
        log_frame = tk.Frame(self.root, bg='#f0f0f0')
        log_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=(10, 20))
        
        tk.Label(
            log_frame,
            text="运行日志:",
            font=("微软雅黑", 10),
            bg='#f0f0f0'
        ).pack(anchor=tk.W)
        
        self.log_text = tk.Text(
            log_frame,
            height=4,
            font=("Consolas", 9),
            bg='#ffffff',
            fg='#333333',
            relief=tk.SUNKEN,
            borderwidth=1
        )
        self.log_text.pack(fill=tk.BOTH, expand=True)
        
        # 滚动条
        scrollbar = ttk.Scrollbar(self.log_text)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.log_text.config(yscrollcommand=scrollbar.set)
        scrollbar.config(command=self.log_text.yview)
        
    def update_interval(self):
        """更新提醒间隔"""
        try:
            self.interval_minutes = int(self.interval_var.get())
            self.save_settings()
            self.log_message(f"提醒间隔已更新为 {self.interval_minutes} 分钟")
        except ValueError:
            self.interval_var.set(str(self.interval_minutes))
            
    def start_reminder(self):
        """开始提醒"""
        if not self.is_running:
            self.is_running = True
            self.start_button.config(state=tk.DISABLED)
            self.stop_button.config(state=tk.NORMAL)
            self.status_label.config(text="状态: 运行中", fg='#4CAF50')
            
            # 启动提醒线程
            self.reminder_thread = threading.Thread(target=self.reminder_loop, daemon=True)
            self.reminder_thread.start()
            
            self.log_message("拍照提醒器已启动")
            self.calculate_next_reminder()
            
    def stop_reminder(self):
        """停止提醒"""
        if self.is_running:
            self.is_running = False
            self.start_button.config(state=tk.NORMAL)
            self.stop_button.config(state=tk.DISABLED)
            self.status_label.config(text="状态: 已停止", fg='#666666')
            self.next_reminder_label.config(text="下次提醒: --:--")
            
            self.log_message("拍照提醒器已停止")
            
    def reminder_loop(self):
        """提醒循环"""
        while self.is_running:
            try:
                # 等待指定时间
                time.sleep(self.interval_minutes * 60)
                
                if self.is_running:
                    # 发出提醒
                    self.play_reminder_sound()
                    
                    # 更新日志
                    current_time = datetime.now().strftime("%H:%M:%S")
                    self.log_message(f"提醒时间: {current_time} - 该拍照了！")
                    
                    # 计算下次提醒时间
                    self.calculate_next_reminder()
                    
            except Exception as e:
                self.log_message(f"错误: {str(e)}")
                
    def play_reminder_sound(self):
        """播放提醒声音 - 多种方法"""
        try:
            # 方法1: 使用winsound (Windows)
            if platform.system() == "Windows":
                try:
                    import winsound
                    winsound.MessageBeep(winsound.MB_ICONEXCLAMATION)
                    return
                except:
                    pass
            
            # 方法2: 使用beep (跨平台)
            try:
                import winsound
                for _ in range(3):  # 连续响3次
                    winsound.Beep(800, 200)  # 800Hz, 200ms
                    time.sleep(0.1)
                return
            except:
                pass
            
            # 方法3: 使用系统命令
            if platform.system() == "Windows":
                os.system("echo ")  # 响铃字符
            else:
                os.system("echo -e '\a'")  # Linux/Mac响铃
                
        except Exception as e:
            self.log_message(f"播放声音失败: {str(e)}")
            
    def test_sound(self):
        """测试声音"""
        self.play_reminder_sound()
        self.log_message("声音测试完成")
        
    def immediate_reminder(self):
        """立即提醒"""
        self.play_reminder_sound()
        self.log_message("立即提醒已触发")
        
    def calculate_next_reminder(self):
        """计算下次提醒时间"""
        if self.is_running:
            next_time = datetime.now() + timedelta(minutes=self.interval_minutes)
            next_time_str = next_time.strftime("%H:%M")
            self.next_reminder_label.config(text=f"下次提醒: {next_time_str}")
            
    def log_message(self, message):
        """添加日志消息"""
        current_time = datetime.now().strftime("%H:%M:%S")
        log_entry = f"[{current_time}] {message}\n"
        
        # 在主线程中更新UI
        self.root.after(0, self._update_log, log_entry)
        
    def _update_log(self, log_entry):
        """在主线程中更新日志"""
        self.log_text.insert(tk.END, log_entry)
        self.log_text.text.see(tk.END)
        
        # 限制日志行数
        lines = self.log_text.get("1.0", tk.END).split('\n')
        if len(lines) > 100:
            self.log_text.delete("1.0", "2.0")
            
    def save_settings(self):
        """保存设置"""
        settings = {
            'interval_minutes': self.interval_minutes
        }
        try:
            with open('reminder_settings.json', 'w', encoding='utf-8') as f:
                json.dump(settings, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"保存设置失败: {e}")
            
    def load_settings(self):
        """加载设置"""
        try:
            if os.path.exists('reminder_settings.json'):
                with open('reminder_settings.json', 'r', encoding='utf-8') as f:
                    settings = json.load(f)
                    self.interval_minutes = settings.get('interval_minutes', 15)
                    self.interval_var.set(str(self.interval_minutes))
        except Exception as e:
            print(f"加载设置失败: {e}")
            
    def run(self):
        """运行程序"""
        # 设置窗口关闭事件
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
        
        # 启动主循环
        self.root.mainloop()
        
    def on_closing(self):
        """窗口关闭事件"""
        if self.is_running:
            self.stop_reminder()
        self.save_settings()
        self.root.destroy()

def main():
    """主函数"""
    app = 拍照提醒器()
    app.run()

if __name__ == "__main__":
    main()