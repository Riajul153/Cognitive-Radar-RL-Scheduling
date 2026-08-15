from playwright.sync_api import sync_playwright
import os
import time

def take_screenshots():
    dashboard_path = f"file:///{os.path.abspath('dashboard/index.html').replace(os.sep, '/')}"
    output_dir = os.path.abspath("project_archive/paper/dashboard_snapshots")
    os.makedirs(output_dir, exist_ok=True)
    
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={'width': 1920, 'height': 1080})
        print(f"Loading {dashboard_path}...")
        page.goto(dashboard_path)
        
        # Wait for Plotly to render the graphs
        print("Waiting for graphs to render...")
        time.sleep(3) 
        
        # Take full page overview screenshot
        overview_path = os.path.join(output_dir, "actual_dashboard_overview.png")
        page.screenshot(path=overview_path)
        print(f"Saved {overview_path}")
        
        # Take a specific screenshot of the 3D beam pattern plot (assuming it has an id like 'plot-beam' or similar)
        # Let's take a screenshot of a bounding box of the top-left area where the 3D plot is likely located
        # or we can just find the div containing the plot if we know its ID.
        # Wait, in the prompt earlier, the dashboard has a layout. I'll just screenshot the specific div.
        try:
            # Let's check the HTML for IDs. We'll try common IDs, otherwise just take a cropped region.
            # We know it's CSS grid. Let's just find all elements with class 'plot-container'
            beam_plot = page.locator("#beam-plot").first
            if beam_plot.is_visible():
                beam_path = os.path.join(output_dir, "actual_beam_closeup.png")
                beam_plot.screenshot(path=beam_path)
                print(f"Saved {beam_path}")
            else:
                # Fallback to cropping top-left quadrant
                page.screenshot(path=os.path.join(output_dir, "actual_beam_closeup.png"), clip={'x': 50, 'y': 100, 'width': 800, 'height': 600})
                print("Saved fallback cropped beam plot.")
        except Exception as e:
            print(f"Failed to clip beam plot: {e}")
            page.screenshot(path=os.path.join(output_dir, "actual_beam_closeup.png"), clip={'x': 50, 'y': 100, 'width': 800, 'height': 600})
            
        browser.close()

if __name__ == "__main__":
    take_screenshots()
