import os
from playwright.sync_api import sync_playwright

def download_toffeeshare(url, save_directory):
    print(f"Starting headless browser to connect to: {url}")
    
    with sync_playwright() as p:
        # Launch browser in headless mode (no GUI required)
        browser = p.chromium.launch(headless=True)
        
        # Create a context that explicitly allows downloads
        context = browser.new_context(accept_downloads=True)
        page = context.new_page()
        
        try:
            page.goto(url)
            print("Page loaded. Waiting for P2P connection with your local machine...")
            
            # Wait for the download event to trigger. 
            # timeout=0 ensures it won't time out while transferring a massive file.
            with page.expect_download(timeout=0) as download_info:
                # Playwright looks for a button containing the word "Download" and clicks it
                # It will automatically wait for the button to appear once the P2P link is ready
                download_button = page.get_by_role("button", name="Download")
                download_button.wait_for(state="visible", timeout=60000) # wait up to 60s for connection
                print("Connection established! Clicking download...")
                download_button.click()
                
            download = download_info.value
            file_name = download.suggested_filename
            save_path = os.path.join(save_directory, file_name)
            
            print(f"Downloading stream for '{file_name}'... Please wait.")
            download.save_as(save_path)
            print(f"Success! File saved to: {save_path}")

        except Exception as e:
            print(f"\n[ERROR] The transfer failed: {str(e)}")
            print("Make sure the ToffeeShare tab is still open on your local computer!")
            
        finally:
            browser.close()

if __name__ == "__main__":
    
    toffee_url = "https://toffeeshare.com/c/PzGYt6VsQ1"
    destination_folder = os.getcwd() 
    download_toffeeshare(toffee_url, destination_folder)
