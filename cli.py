"""
Main entry point for Urban Pulse
"""

import click
import logging
import os
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

@click.group()
def cli():
    """Urban Pulse Traffic Forecasting System"""
    pass

@cli.command()
def prepare_data():
    """Prepare training data from raw files"""
    click.echo("Preparing data...")
    os.system("python scripts/prepare_data.py")

@cli.command()
def build_graph():
    """Build road network graph"""
    click.echo("Building graph...")
    os.system("python scripts/build_graph.py")

@cli.command()
def train():
    """Train Graph WaveNet model"""
    click.echo("Starting training...")
    os.system("python scripts/train.py")

@cli.command()
@click.option('--host', default='0.0.0.0', help='API host')
@click.option('--port', default=8000, help='API port')
def serve(host, port):
    """Start inference API server"""
    click.echo(f"Starting API server on {host}:{port}...")
    os.system(f"uvicorn inference.api:app --host {host} --port {port}")

@cli.command()
def docker_build():
    """Build Docker images"""
    click.echo("Building Docker images...")
    os.system("docker-compose -f docker/docker-compose.yml build")

@cli.command()
def docker_up():
    """Start Docker containers"""
    click.echo("Starting Docker containers...")
    os.system("docker-compose -f docker/docker-compose.yml up -d")

@cli.command()
def docker_down():
    """Stop Docker containers"""
    click.echo("Stopping Docker containers...")
    os.system("docker-compose -f docker/docker-compose.yml down")

@cli.command()
def test():
    """Run tests"""
    click.echo("Running tests...")
    os.system("pytest tests/ -v")

if __name__ == '__main__':
    cli()
