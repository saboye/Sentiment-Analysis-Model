const { test, expect } = require('@playwright/test');

test.describe('Sentiment Analysis App - E2E', () => {
  test.describe('Initial page load & generic UI', () => {
    test('renders generic headings, form controls, and no removed branding', async ({ page }) => {
      const pageErrors = [];
      page.on('pageerror', (err) => pageErrors.push(err));

      await page.goto('/');

      await expect(page).toHaveTitle('Sentiment Analysis');
      await expect(page.locator('h1')).toHaveText('Sentiment Analysis');
      await expect(page.locator('.subtitle')).toContainText('Analyze Sentiment');

      const bodyText = await page.locator('body').innerText();
      for (const removed of ['Bellevue University', 'Week 5', '5.2 Exercise', 'Author:']) {
        expect(bodyText).not.toContain(removed);
      }

      const textarea = page.locator('#review');
      await expect(textarea).toBeVisible();
      await expect(textarea).toHaveValue('');
      await expect(textarea).toHaveAttribute('required', '');
      await expect(textarea).toHaveAttribute('placeholder', 'Type or paste your text here...');

      await expect(page.getByRole('button', { name: 'Analyze Sentiment' })).toBeVisible();
      await expect(page.getByRole('button', { name: 'Clear' })).toBeVisible();
      await expect(page.locator('#result')).toHaveCount(0);

      expect(pageErrors).toEqual([]);
    });

    test('loads static background image successfully', async ({ request }) => {
      const response = await request.get('/static/background-color.jpg');
      expect(response.status()).toBe(200);
      expect(response.headers()['content-type']).toContain('image/');
    });
  });

  test.describe('Form validation', () => {
    test('prevents submission when textarea is empty', async ({ page }) => {
      await page.goto('/');

      await page.getByRole('button', { name: 'Analyze Sentiment' }).click();

      const isValueMissing = await page.locator('#review').evaluate((el) => el.validity.valueMissing);
      expect(isValueMissing).toBe(true);
      await expect(page.locator('#result')).toHaveCount(0);
    });
  });

  test.describe('Sentiment predictions', () => {
    test('classifies positive text and preserves input', async ({ page }) => {
      const text = 'great best perfect love';
      await page.goto('/');

      await page.locator('#review').fill(text);
      await page.getByRole('button', { name: 'Analyze Sentiment' }).click();

      const result = page.locator('#result');
      await expect(result).toBeVisible();
      await expect(result).toHaveClass(/positive/);
      await expect(result).toContainText('😊 Positive');
      await expect(page.locator('#review')).toHaveValue(text);
    });

    test('classifies negative text and preserves input', async ({ page }) => {
      const text = 'worst bad poor';
      await page.goto('/');

      await page.locator('#review').fill(text);
      await page.getByRole('button', { name: 'Analyze Sentiment' }).click();

      const result = page.locator('#result');
      await expect(result).toBeVisible();
      await expect(result).toHaveClass(/negative/);
      await expect(result).toContainText('😞 Negative');
      await expect(page.locator('#review')).toHaveValue(text);
    });

    test('updates sentiment across consecutive submissions', async ({ page }) => {
      await page.goto('/');

      await page.locator('#review').fill('great best perfect love');
      await page.getByRole('button', { name: 'Analyze Sentiment' }).click();
      await expect(page.locator('#result')).toHaveClass(/positive/);

      await page.locator('#review').fill('worst bad poor');
      await page.getByRole('button', { name: 'Analyze Sentiment' }).click();
      await expect(page.locator('#result')).toHaveClass(/negative/);
      await expect(page.locator('#result')).toContainText('😞 Negative');
    });
  });

  test.describe('Clear button behavior', () => {
    test('clears textarea, hides result, and focuses textarea after prediction', async ({ page }) => {
      await page.goto('/');

      await page.locator('#review').fill('great best perfect love');
      await page.getByRole('button', { name: 'Analyze Sentiment' }).click();
      await expect(page.locator('#result')).toBeVisible();

      await page.getByRole('button', { name: 'Clear' }).click();

      await expect(page.locator('#review')).toHaveValue('');
      await expect(page.locator('#review')).toBeFocused();
      await expect(page.locator('#result')).toBeHidden();
      await expect(page.locator('#result')).toHaveText('');
    });

    test('clears typed text cleanly before any submission without errors', async ({ page }) => {
      const pageErrors = [];
      page.on('pageerror', (err) => pageErrors.push(err));

      await page.goto('/');
      await page.locator('#review').fill('Draft text before submit');
      await page.getByRole('button', { name: 'Clear' }).click();

      await expect(page.locator('#review')).toHaveValue('');
      await expect(page.locator('#review')).toBeFocused();
      expect(pageErrors).toEqual([]);
    });
  });

  test.describe('Edge cases & security', () => {
    test('handles very long text input', async ({ page }) => {
      const longText = 'great '.repeat(500).trim();
      await page.goto('/');

      await page.locator('#review').fill(longText);
      await page.getByRole('button', { name: 'Analyze Sentiment' }).click();

      await expect(page.locator('#result')).toBeVisible();
      await expect(page.locator('#review')).toHaveValue(longText);
    });

    test('handles unicode, special characters, and emojis', async ({ page }) => {
      const text = 'Très bien! 素晴らしい! @#$% great 😊👍';
      await page.goto('/');

      await page.locator('#review').fill(text);
      await page.getByRole('button', { name: 'Analyze Sentiment' }).click();

      await expect(page.locator('#result')).toBeVisible();
      await expect(page.locator('#review')).toHaveValue(text);
    });

    test('handles whitespace-only input without crashing', async ({ page }) => {
      await page.goto('/');

      await page.locator('#review').fill('     ');
      await page.getByRole('button', { name: 'Analyze Sentiment' }).click();

      await expect(page.locator('#result')).toBeVisible();
    });

    test('prevents XSS execution from script tags in input', async ({ page }) => {
      const xssPayload = '<script>window.__xssExecuted = true;</script>';
      await page.goto('/');

      await page.locator('#review').fill(xssPayload);
      await page.getByRole('button', { name: 'Analyze Sentiment' }).click();

      const xssExecuted = await page.evaluate(() => Boolean(window.__xssExecuted));
      expect(xssExecuted).toBe(false);
      await expect(page.locator('#review')).toHaveValue(xssPayload);
      await expect(page.locator('#result')).toBeVisible();
    });
  });

  test.describe('Responsive layout', () => {
    test('renders cleanly on mobile viewport without horizontal overflow', async ({ page }) => {
      await page.setViewportSize({ width: 375, height: 667 });
      await page.goto('/');

      await expect(page.locator('.container')).toBeVisible();
      await expect(page.locator('#review')).toBeVisible();
      await expect(page.getByRole('button', { name: 'Analyze Sentiment' })).toBeVisible();
      await expect(page.getByRole('button', { name: 'Clear' })).toBeVisible();

      const hasHorizontalOverflow = await page.evaluate(
        () => document.documentElement.scrollWidth > document.documentElement.clientWidth
      );
      expect(hasHorizontalOverflow).toBe(false);
    });
  });
});
