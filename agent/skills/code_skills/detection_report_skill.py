#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
检测报告生成技能

根据检测结果生成pdf/xlsx/txt/md等格式的报告。
"""

import os
import json
from datetime import datetime
from typing import List, Dict, Any
from ..base_skill import BaseSkill


class DetectionReportSkill(BaseSkill):
    skill_name = "detection_report"
    skill_display_name = "检测报告生成"
    skill_description = "根据检测结果生成pdf/xlsx/txt/md等格式的报告"
    skill_keywords = ["生成报告", "检测报告", "分析报告", "汇总结果"]
    skill_version = "1.0.0"
    required_tools = []

    skill_params = {
        "type": "object",
        "required": ["results"],
        "properties": {
            "results": {
                "type": "array",
                "description": "检测结果列表"
            },
            "report_type": {
                "type": "string",
                "description": "报告类型 'pdf', 'xlsx', 'txt', 'md'",
                "default": "md"
            }
        }
    }

    def __init__(self, config=None, logger=None, tool_executor=None, body=None, **kwargs):
        super().__init__(config, logger, tool_executor, body, **kwargs)
        self.report_dir = os.path.join(config.BASE_DIR, 'outputs')
        os.makedirs(self.report_dir, exist_ok=True)

    def run(self, params: Dict[str, Any]) -> Dict[str, Any]:
        results = params["results"]
        report_type = params.get("report_type", "md")
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        report_name = f"detection_report_{timestamp}"

        if report_type == 'md':
            return self._generate_md_report(results, report_name)
        elif report_type == 'txt':
            return self._generate_txt_report(results, report_name)
        elif report_type == 'xlsx':
            return self._generate_xlsx_report(results, report_name)
        elif report_type == 'pdf':
            return self._generate_pdf_report(results, report_name)
        else:
            return {'success': False, 'error': '不支持的报告类型'}

    def _generate_md_report(self, results: List[Dict[str, Any]],
                           report_name: str) -> Dict[str, Any]:
        content = f"# 零样本故障检测报告\n\n"
        content += f"**生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
        content += f"**检测总数**: {len(results)}\n\n"

        abnormal_count = sum(1 for r in results if r.get('status') == '异常')
        normal_count = len(results) - abnormal_count
        content += f"**异常数量**: {abnormal_count}\n\n"
        content += f"**正常数量**: {normal_count}\n\n"

        content += "## 检测结果详情\n\n"
        content += "| 文件名 | 状态 | 置信度 | 描述 |\n"
        content += "|--------|------|--------|------|\n"

        for result in results:
            content += f"| {result.get('file_name', '')} | {result.get('status', '')} | "
            content += f"{result.get('confidence', 0):.4f} | {result.get('description', '')} |\n"

        file_path = os.path.join(self.report_dir, f"{report_name}.md")
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(content)

        return {
            'success': True,
            'file_path': file_path,
            'file_name': f"{report_name}.md",
            'report_type': 'md',
            'content': content
        }

    def _generate_txt_report(self, results: List[Dict[str, Any]],
                            report_name: str) -> Dict[str, Any]:
        content = f"零样本故障检测报告\n\n"
        content += f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
        content += f"检测总数: {len(results)}\n"

        abnormal_count = sum(1 for r in results if r.get('status') == '异常')
        normal_count = len(results) - abnormal_count
        content += f"异常数量: {abnormal_count}\n"
        content += f"正常数量: {normal_count}\n\n"

        content += "=" * 50 + "\n"
        content += "检测结果详情\n"
        content += "=" * 50 + "\n\n"

        for i, result in enumerate(results, 1):
            content += f"[{i}] 文件名: {result.get('file_name', '')}\n"
            content += f"    状态: {result.get('status', '')}\n"
            content += f"    置信度: {result.get('confidence', 0):.4f}\n"
            content += f"    描述: {result.get('description', '')}\n\n"

        file_path = os.path.join(self.report_dir, f"{report_name}.txt")
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(content)

        return {
            'success': True,
            'file_path': file_path,
            'file_name': f"{report_name}.txt",
            'report_type': 'txt',
            'content': content
        }

    def _generate_xlsx_report(self, results: List[Dict[str, Any]],
                             report_name: str) -> Dict[str, Any]:
        try:
            import openpyxl
            from openpyxl.styles import Font, Alignment, PatternFill

            wb = openpyxl.Workbook()
            ws = wb.active
            ws.title = "检测结果"

            headers = ['序号', '文件名', '状态', '置信度', '描述']
            for col, header in enumerate(headers, 1):
                cell = ws.cell(row=1, column=col, value=header)
                cell.font = Font(bold=True)
                cell.fill = PatternFill(start_color='4472C4', end_color='4472C4', fill_type='solid')
                cell.font = Font(bold=True, color='FFFFFF')

            abnormal_fill = PatternFill(start_color='FCE4EC', end_color='FCE4EC', fill_type='solid')
            normal_fill = PatternFill(start_color='E8F5E9', end_color='E8F5E9', fill_type='solid')

            for row, result in enumerate(results, 2):
                ws.cell(row=row, column=1, value=row-1)
                ws.cell(row=row, column=2, value=result.get('file_name', ''))

                status_cell = ws.cell(row=row, column=3, value=result.get('status', ''))
                if result.get('status') == '异常':
                    status_cell.fill = abnormal_fill
                else:
                    status_cell.fill = normal_fill

                ws.cell(row=row, column=4, value=result.get('confidence', 0))
                ws.cell(row=row, column=5, value=result.get('description', ''))

            for col in range(1, 6):
                ws.column_dimensions[openpyxl.utils.get_column_letter(col)].width = 20

            file_path = os.path.join(self.report_dir, f"{report_name}.xlsx")
            wb.save(file_path)

            return {
                'success': True,
                'file_path': file_path,
                'file_name': f"{report_name}.xlsx",
                'report_type': 'xlsx'
            }
        except ImportError:
            return {'success': False, 'error': '需要安装openpyxl库'}
        except Exception as e:
            return {'success': False, 'error': str(e)}

    def _generate_pdf_report(self, results: List[Dict[str, Any]],
                            report_name: str) -> Dict[str, Any]:
        try:
            from reportlab.lib import colors
            from reportlab.lib.pagesizes import letter
            from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph
            from reportlab.lib.styles import getSampleStyleSheet

            file_path = os.path.join(self.report_dir, f"{report_name}.pdf")
            doc = SimpleDocTemplate(file_path, pagesize=letter)
            elements = []

            styles = getSampleStyleSheet()
            elements.append(Paragraph("零样本故障检测报告", styles['Title']))
            elements.append(Paragraph(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", styles['Normal']))
            elements.append(Paragraph(f"检测总数: {len(results)}", styles['Normal']))

            abnormal_count = sum(1 for r in results if r.get('status') == '异常')
            elements.append(Paragraph(f"异常数量: {abnormal_count}", styles['Normal']))
            elements.append(Paragraph(f"正常数量: {len(results) - abnormal_count}", styles['Normal']))

            data = [['序号', '文件名', '状态', '置信度', '描述']]
            for i, result in enumerate(results, 1):
                data.append([
                    str(i),
                    result.get('file_name', ''),
                    result.get('status', ''),
                    f"{result.get('confidence', 0):.4f}",
                    result.get('description', '')[:50]
                ])

            table = Table(data)
            table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
                ('GRID', (0, 0), (-1, -1), 1, colors.black)
            ]))
            elements.append(table)

            doc.build(elements)

            return {
                'success': True,
                'file_path': file_path,
                'file_name': f"{report_name}.pdf",
                'report_type': 'pdf'
            }
        except ImportError:
            return {'success': False, 'error': '需要安装reportlab库'}
        except Exception as e:
            return {'success': False, 'error': str(e)}