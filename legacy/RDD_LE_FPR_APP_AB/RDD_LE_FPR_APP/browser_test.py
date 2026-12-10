"""Optional development QA: actual Chromium + cache, requires playwright/chromium."""
import app,threading,os
from playwright.sync_api import sync_playwright
server=app.ThreadingHTTPServer(('127.0.0.1',0),app.Handler);threading.Thread(target=server.serve_forever,daemon=True).start()
try:
 with sync_playwright() as p:
  browser=p.chromium.launch(executable_path=os.environ.get('CHROMIUM_PATH','/usr/bin/chromium'),headless=True,args=['--no-sandbox'])
  page=browser.new_page(viewport={'width':1440,'height':1100},accept_downloads=True);errors=[];page.on('pageerror',lambda err:errors.append(str(err)))
  page.goto(f'http://127.0.0.1:{server.server_port}');page.wait_for_function("document.querySelector('#sampleSelect').options.length===1186")
  page.get_by_role('button',name='Kiểm chứng cache',exact=True).click();page.get_by_role('button',name='Xem một mẫu',exact=True).click();page.wait_for_function("document.querySelector('#status').textContent.includes('Đã tính lại')")
  assert 'Sơ đồ' in page.locator('#modeInfo').inner_text();assert 'TP' in page.locator('#statsA').inner_text()
  page.locator('#thresholdMode').select_option('custom');page.locator('#ta').fill('0.8');page.locator('#ta').press('Tab');assert 'tùy chỉnh' in page.locator('#modeInfo').inner_text();page.locator('#thresholdMode').select_option('locked')
  with page.expect_download() as d:page.get_by_role('button',name='Xuất kết quả JSON').click()
  assert d.value.suggested_filename=='rdd_ab.json'
  page.get_by_role('button',name='Tính lại toàn bộ 1.186 ảnh').click();page.wait_for_function("document.querySelector('#status').textContent.includes('Hoàn thành kiểm chứng cache')",timeout=90000);assert '19.65%' in page.locator('#verifyResults').inner_text()
  page.screenshot(path=str(app.ROOT/'preview.png'),full_page=True)
  page.get_by_role('button',name='Benchmark đã khóa').click();assert '1879' in page.locator('#benchmark').inner_text();assert not errors,errors
  browser.close()
  print('PASS Chromium UI: load, cache sample, thresholds, JSON download, recompute full cache, benchmark, no JS errors')
finally:server.shutdown();server.server_close()
