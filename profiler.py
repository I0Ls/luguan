# luguan/profiler.py
# I0L_S™
# © 2026 I0L_S
import time
from collections import defaultdict

class Profiler:
    """
    GPU性能分析器
    自动记录每个kernel的调用次数、总耗时、平均耗时
    纯Python实现，零外部依赖
    """
    
    def __init__(self):
        self._stats = defaultdict(lambda: {
            'calls': 0,
            'total_ms': 0.0,
            'min_ms': float('inf'),
            'max_ms': 0.0,
            'last_ms': 0.0,
        })
    
    def record(self, name: str, time_ms: float):
        """记录一次kernel调用"""
        s = self._stats[name]
        s['calls'] += 1
        s['total_ms'] += time_ms
        s['min_ms'] = min(s['min_ms'], time_ms)
        s['max_ms'] = max(s['max_ms'], time_ms)
        s['last_ms'] = time_ms
    
    def get_report(self) -> list:
        """获取性能报告数据"""
        rows = []
        for name, s in sorted(self._stats.items(), key=lambda x: -x[1]['total_ms']):
            avg = s['total_ms'] / s['calls'] if s['calls'] > 0 else 0
            rows.append({
                'Kernel': name,
                'Calls': s['calls'],
                'Total(ms)': round(s['total_ms'], 3),
                'Avg(ms)': round(avg, 3),
                'Min(ms)': round(s['min_ms'], 3),
                'Max(ms)': round(s['max_ms'], 3),
                'Last(ms)': round(s['last_ms'], 3),
            })
        return rows
    
    @staticmethod
    def _fmt_row(cells, widths):
        """格式化一行表格"""
        parts = []
        for i, (cell, w) in enumerate(zip(cells, widths)):
            if i == 0:
                # 第一列左对齐
                parts.append(str(cell).ljust(w))
            else:
                # 其余列右对齐
                parts.append(str(cell).rjust(w))
        return " | ".join(parts)
    
    def print_report(self):
        """打印性能报告"""
        rows = self.get_report()
        if not rows:
            print("[LUGUAN Profiler] No kernels recorded")
            return
        
        # 计算列宽
        headers = ['Kernel', 'Calls', 'Total(ms)', 'Avg(ms)', 'Min(ms)', 'Max(ms)', 'Last(ms)']
        widths = [len(h) for h in headers]
        for r in rows:
            for i, h in enumerate(headers):
                widths[i] = max(widths[i], len(str(r[h])))
        
        # 添加padding
        widths = [w + 2 for w in widths]
        
        # 分隔线
        total_width = sum(widths) + 3 * (len(headers) - 1)
        
        print("\n" + "=" * total_width)
        print("LUGUAN GPU Profiler Report")
        print("=" * total_width)
        
        # 表头
        print(self._fmt_row(headers, widths))
        print("-" * total_width)
        
        # 数据行
        for r in rows:
            cells = [r[h] for h in headers]
            print(self._fmt_row(cells, widths))
        
        print("=" * total_width)
