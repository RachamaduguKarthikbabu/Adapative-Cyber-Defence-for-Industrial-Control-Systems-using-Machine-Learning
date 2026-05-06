import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from fpdf import FPDF
import io
import datetime

class SOCReport(FPDF):
    def header(self):
        self.set_fill_color(22, 27, 34) # Dark background for header
        self.rect(0, 0, 210, 40, 'F')
        self.set_font('Arial', 'B', 24)
        self.set_text_color(88, 166, 255) # Blue
        self.cell(0, 20, 'AI-NIDS SECURITY REPORT', 0, 1, 'C')
        self.set_font('Arial', 'I', 10)
        self.set_text_color(139, 148, 158)
        self.cell(0, 10, f'Generated on: {datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")}', 0, 1, 'C')
        self.ln(10)

    def footer(self):
        self.set_y(-15)
        self.set_font('Arial', 'I', 8)
        self.set_text_color(139, 148, 158)
        self.cell(0, 10, f'Page {self.page_no()}', 0, 0, 'C')

def generate_pdf_report(timeline_data):
    """Generate a visual SOC report in PDF format"""
    df = pd.DataFrame(timeline_data)
    
    pdf = SOCReport()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)
    
    # --- EXECUTIVE SUMMARY ---
    pdf.set_font('Arial', 'B', 16)
    pdf.set_text_color(0, 0, 0)
    pdf.cell(0, 10, '1. Executive Summary', 0, 1, 'L')
    pdf.set_font('Arial', '', 12)
    
    total_packets = len(df)
    attacks = len(df[df['Threat Level'] != 'Low'])
    critical = len(df[df['Threat Level'] == 'Critical'])
    
    pdf.multi_cell(0, 10, f"This report summarizes the network activity captured by the AI-NIDS system. "
                         f"A total of {total_packets} packets were analyzed, of which {attacks} were identified as suspicious or malicious. "
                         f"A total of {critical} critical threats were detected requiring immediate attention.")
    pdf.ln(5)

    # --- VISUAL ANALYTICS ---
    pdf.set_font('Arial', 'B', 16)
    pdf.cell(0, 10, '2. Visual Threat Analytics', 0, 1, 'L')
    pdf.ln(5)

    # 1. Generate Bar Chart (Threat Distribution)
    plt.style.use('dark_background')
    fig, ax = plt.subplots(figsize=(8, 4))
    df['TimeMin'] = df['Timestamp'].str[:5]
    freq = df.groupby(['Threat Level']).size()
    colors = {'Low': '#3fb950', 'Medium': '#faca2b', 'High': '#ffa421', 'Critical': '#ff4b4b'}
    available_colors = [colors.get(x, '#8b949e') for x in freq.index]
    
    freq.plot(kind='bar', ax=ax, color=available_colors)
    ax.set_title('Threat Distribution', color='#e6edf3')
    ax.set_ylabel('Packet Count')
    plt.tight_layout()
    
    img_buf_bar = io.BytesIO()
    plt.savefig(img_buf_bar, format='png', dpi=100)
    plt.close(fig)
    img_buf_bar.seek(0)
    pdf.image(img_buf_bar.getvalue(), x=15, w=180)
    pdf.ln(10)

    # 2. Generate Pie Chart (Detection Breakdown)
    fig, ax = plt.subplots(figsize=(8, 4))
    label_counts = df['Prediction'].value_counts()
    label_counts.plot(kind='pie', ax=ax, autopct='%1.1f%%', startangle=90, colors=plt.cm.Set3.colors)
    ax.set_title('Detection Breakdown', color='#e6edf3')
    ax.set_ylabel('')
    plt.tight_layout()
    
    img_buf_pie = io.BytesIO()
    plt.savefig(img_buf_pie, format='png', dpi=100)
    plt.close(fig)
    img_buf_pie.seek(0)
    pdf.image(img_buf_pie.getvalue(), x=15, w=180)
    pdf.ln(10)

    # --- ACTIVITY LOG TABLE ---
    pdf.set_font('Arial', 'B', 16)
    pdf.cell(0, 10, '3. Detailed Activity Log', 0, 1, 'L')
    pdf.ln(5)
    
    # Table Header
    pdf.set_font('Arial', 'B', 10)
    pdf.set_fill_color(240, 240, 240)
    pdf.cell(40, 10, 'Timestamp', 1, 0, 'C', 1)
    pdf.cell(60, 10, 'Classification', 1, 0, 'C', 1)
    pdf.cell(40, 10, 'Threat Level', 1, 0, 'C', 1)
    pdf.cell(50, 10, 'Compliance', 1, 1, 'C', 1)
    
    # Table Rows
    pdf.set_font('Arial', '', 9)
    for index, row in df.iterrows():
        # Handle colors for threat levels in table text? (Text only for now)
        pdf.cell(40, 8, row['Timestamp'], 1, 0, 'C')
        pdf.cell(60, 8, row['Prediction'], 1, 0, 'C')
        pdf.cell(40, 8, row['Threat Level'], 1, 0, 'C')
        
        match = "MATCH" if str(row['Prediction']).upper() == str(row['Actual']).upper() else "MISMATCH"
        if str(row['Actual']) in ["Unknown", "Unknown Custom"]: match = "N/A"
        pdf.cell(50, 8, match, 1, 1, 'C')

    # Return as bytes. Note: fpdf2 output() returns bytearray, we cast to bytes
    return bytes(pdf.output())
