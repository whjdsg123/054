import os
import numpy as np
from typing import List, Dict, Any, Optional
from datetime import datetime

try:
    from reportlab.lib.pagesizes import letter
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak
    from reportlab.graphics.shapes import Drawing
    from reportlab.graphics.charts.piecharts import Pie
    from reportlab.graphics.charts.barcharts import VerticalBarChart
    REPORTLAB_AVAILABLE = True
except ImportError:
    REPORTLAB_AVAILABLE = False


class ReportGenerator:
    def __init__(self):
        self.styles = None
        if REPORTLAB_AVAILABLE:
            self.styles = getSampleStyleSheet()
            self._setup_styles()
    
    def _setup_styles(self):
        if not REPORTLAB_AVAILABLE:
            return
        
        self.title_style = ParagraphStyle(
            'TitleStyle',
            parent=self.styles['Title'],
            fontSize=18,
            spaceAfter=20,
            alignment=1
        )
        
        self.heading_style = ParagraphStyle(
            'HeadingStyle',
            parent=self.styles['Heading2'],
            fontSize=14,
            spaceAfter=10,
            spaceBefore=15
        )
        
        self.normal_style = ParagraphStyle(
            'NormalStyle',
            parent=self.styles['Normal'],
            fontSize=10,
            spaceAfter=6
        )
    
    def generate_report(
        self,
        results: List[Dict[str, Any]],
        statistics: Dict[str, Any],
        output_path: str,
        title: str = "建筑物提取统计报告",
        include_images: bool = False
    ) -> str:
        if not REPORTLAB_AVAILABLE:
            return self._generate_simple_report(results, statistics, output_path)
        
        doc = SimpleDocTemplate(
            output_path,
            pagesize=letter,
            rightMargin=72,
            leftMargin=72,
            topMargin=72,
            bottomMargin=72
        )
        
        story = []
        
        story.append(Paragraph(title, self.title_style))
        story.append(Spacer(1, 12))
        
        generated_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        story.append(Paragraph(f"生成时间: {generated_time}", self.normal_style))
        story.append(Spacer(1, 20))
        
        story.append(Paragraph("一、处理概述", self.heading_style))
        
        overview_data = [
            ['总图像数', str(statistics.get('total_images', 0))],
            ['总建筑物数', str(statistics.get('total_buildings', 0))],
            ['总占地面积', f"{statistics.get('total_area', 0):.2f} 平方米"],
            ['平均每图建筑物数', f"{statistics.get('avg_buildings_per_image', 0):.2f}"],
            ['平均每图占地面积', f"{statistics.get('avg_area_per_image', 0):.2f} 平方米"]
        ]
        
        overview_table = Table(overview_data, colWidths=[2*inch, 3*inch])
        overview_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (0, -1), colors.lightblue),
            ('TEXTCOLOR', (0, 0), (-1, -1), colors.black),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (-1, -1), 'Helvetica'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
            ('TOPPADDING', (0, 0), (-1, -1), 6),
            ('GRID', (0, 0), (-1, -1), 1, colors.grey),
        ]))
        story.append(overview_table)
        story.append(Spacer(1, 20))
        
        story.append(Paragraph("二、详细结果", self.heading_style))
        
        detailed_data = [['序号', '文件名', '建筑物数量', '占地面积(平方米)']]
        
        for i, result in enumerate(results):
            if 'error' in result:
                detailed_data.append([
                    str(i + 1),
                    result.get('filename', 'Unknown'),
                    '错误',
                    result.get('error', '处理失败')
                ])
            else:
                detailed_data.append([
                    str(i + 1),
                    result.get('filename', 'Unknown'),
                    str(result.get('building_count', 0)),
                    f"{result.get('total_area', 0):.2f}"
                ])
        
        if len(detailed_data) > 30:
            for row in detailed_data[:30]:
                pass
            
            detailed_data = detailed_data[:30]
            detailed_data.append(['...', '(更多结果省略)', '...', '...'])
        
        detailed_table = Table(detailed_data, colWidths=[0.5*inch, 2.5*inch, 1.2*inch, 1.8*inch])
        detailed_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.darkblue),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 10),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), colors.white),
            ('GRID', (0, 0), (-1, -1), 1, colors.black),
            ('FONTSIZE', (0, 1), (-1, -1), 9),
        ]))
        story.append(detailed_table)
        
        try:
            doc.build(story)
            print(f"报告已生成: {output_path}")
        except Exception as e:
            print(f"生成PDF报告时出错: {e}")
            return self._generate_simple_report(results, statistics, output_path)
        
        return output_path
    
    def _generate_simple_report(
        self,
        results: List[Dict[str, Any]],
        statistics: Dict[str, Any],
        output_path: str
    ) -> str:
        txt_path = output_path.replace('.pdf', '.txt')
        
        with open(txt_path, 'w', encoding='utf-8') as f:
            f.write("=" * 60 + "\n")
            f.write("        建筑物提取统计报告\n")
            f.write("=" * 60 + "\n\n")
            
            generated_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            f.write(f"生成时间: {generated_time}\n\n")
            
            f.write("-" * 60 + "\n")
            f.write("一、处理概述\n")
            f.write("-" * 60 + "\n\n")
            
            f.write(f"总图像数: {statistics.get('total_images', 0)}\n")
            f.write(f"总建筑物数: {statistics.get('total_buildings', 0)}\n")
            f.write(f"总占地面积: {statistics.get('total_area', 0):.2f} 平方米\n")
            f.write(f"平均每图建筑物数: {statistics.get('avg_buildings_per_image', 0):.2f}\n")
            f.write(f"平均每图占地面积: {statistics.get('avg_area_per_image', 0):.2f} 平方米\n\n")
            
            f.write("-" * 60 + "\n")
            f.write("二、详细结果\n")
            f.write("-" * 60 + "\n\n")
            
            f.write(f"{'序号':<6}{'文件名':<30}{'建筑物数量':<12}{'占地面积(平方米)':<20}\n")
            f.write("-" * 68 + "\n")
            
            for i, result in enumerate(results):
                if 'error' in result:
                    f.write(f"{i+1:<6}{result.get('filename', 'Unknown'):<30}错误    {result.get('error', '处理失败')[:15]}\n")
                else:
                    f.write(f"{i+1:<6}{result.get('filename', 'Unknown'):<30}{result.get('building_count', 0):<12}{result.get('total_area', 0):.2f}\n")
            
            f.write("\n" + "=" * 60 + "\n")
            f.write("报告结束\n")
            f.write("=" * 60 + "\n")
        
        print(f"报告已生成: {txt_path}")
        return txt_path
    
    def generate_html_report(
        self,
        results: List[Dict[str, Any]],
        statistics: Dict[str, Any],
        output_path: str
    ) -> str:
        generated_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        html = f'''<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>建筑物提取统计报告</title>
    <style>
        body {{
            font-family: 'Microsoft YaHei', Arial, sans-serif;
            max-width: 1000px;
            margin: 0 auto;
            padding: 20px;
            background-color: #f5f5f5;
        }}
        .report-container {{
            background-color: white;
            padding: 40px;
            border-radius: 8px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }}
        h1 {{
            text-align: center;
            color: #2c3e50;
            border-bottom: 3px solid #3498db;
            padding-bottom: 15px;
        }}
        .metadata {{
            text-align: center;
            color: #7f8c8d;
            margin-bottom: 30px;
        }}
        h2 {{
            color: #2980b9;
            border-left: 4px solid #3498db;
            padding-left: 10px;
            margin-top: 30px;
        }}
        .overview-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 20px;
            margin: 20px 0;
        }}
        .overview-item {{
            background-color: #ecf0f1;
            padding: 20px;
            border-radius: 8px;
            text-align: center;
        }}
        .overview-item .label {{
            color: #7f8c8d;
            font-size: 14px;
            margin-bottom: 5px;
        }}
        .overview-item .value {{
            color: #2c3e50;
            font-size: 24px;
            font-weight: bold;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 20px 0;
        }}
        th, td {{
            border: 1px solid #ddd;
            padding: 12px;
            text-align: left;
        }}
        th {{
            background-color: #3498db;
            color: white;
            font-weight: bold;
        }}
        tr:nth-child(even) {{
            background-color: #f9f9f9;
        }}
        tr:hover {{
            background-color: #f1f1f1;
        }}
        .error {{
            color: #e74c3c;
        }}
    </style>
</head>
<body>
    <div class="report-container">
        <h1>建筑物提取统计报告</h1>
        <div class="metadata">生成时间: {generated_time}</div>
        
        <h2>处理概述</h2>
        <div class="overview-grid">
            <div class="overview-item">
                <div class="label">总图像数</div>
                <div class="value">{statistics.get('total_images', 0)}</div>
            </div>
            <div class="overview-item">
                <div class="label">总建筑物数</div>
                <div class="value">{statistics.get('total_buildings', 0)}</div>
            </div>
            <div class="overview-item">
                <div class="label">总占地面积</div>
                <div class="value">{statistics.get('total_area', 0):.2f} m²</div>
            </div>
            <div class="overview-item">
                <div class="label">平均每图建筑物数</div>
                <div class="value">{statistics.get('avg_buildings_per_image', 0):.2f}</div>
            </div>
        </div>
        
        <h2>详细结果</h2>
        <table>
            <thead>
                <tr>
                    <th>序号</th>
                    <th>文件名</th>
                    <th>建筑物数量</th>
                    <th>占地面积(平方米)</th>
                </tr>
            </thead>
            <tbody>
'''
        
        for i, result in enumerate(results):
            if 'error' in result:
                html += f'''                <tr>
                    <td>{i+1}</td>
                    <td>{result.get('filename', 'Unknown')}</td>
                    <td class="error">错误</td>
                    <td class="error">{result.get('error', '处理失败')}</td>
                </tr>
'''
            else:
                html += f'''                <tr>
                    <td>{i+1}</td>
                    <td>{result.get('filename', 'Unknown')}</td>
                    <td>{result.get('building_count', 0)}</td>
                    <td>{result.get('total_area', 0):.2f}</td>
                </tr>
'''
        
        html += '''            </tbody>
        </table>
    </div>
</body>
</html>'''
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(html)
        
        print(f"HTML报告已生成: {output_path}")
        return output_path
