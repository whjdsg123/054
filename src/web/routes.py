import os
import sys
from flask import Blueprint, render_template, send_from_directory, current_app

main_bp = Blueprint('main', __name__)


@main_bp.route('/')
def index():
    return render_template('index.html')


@main_bp.route('/batch')
def batch():
    return render_template('batch.html')


@main_bp.route('/compare')
def compare():
    return render_template('compare.html')


@main_bp.route('/results/<path:filename>')
def results(filename):
    return send_from_directory(
        current_app.config['RESULT_FOLDER'],
        filename,
        as_attachment=False
    )


@main_bp.route('/download/<path:filename>')
def download(filename):
    return send_from_directory(
        current_app.config['RESULT_FOLDER'],
        filename,
        as_attachment=True
    )
