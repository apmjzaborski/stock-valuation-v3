# USA Stock Valuation V3

Bilingual Streamlit app for simplified valuation of US stocks.

## Features

- US-only stock support
- input by ticker or company name
- DCF with bear / base / bull scenarios
- control valuation using P/FCF
- reverse DCF
- manual assumptions in sidebar
- sensitivity table
- beginner-friendly decision summary
- bilingual mode:
  - Polish
  - English
  - Polish + English

## What the app is for

This app is a **decision-support screening tool**.  
It does **not** provide 99% certainty and is **not** investment advice.

It helps answer:

- does the stock look cheap or expensive under my assumptions?
- is the business quality decent?
- what should I verify before investing?

## Main outputs

- fair value per share
- upside / downside
- valuation label
- business quality score
- data confidence
- reverse DCF implied growth
- sensitivity table

## Decision labels

- strongly undervalued
- moderately undervalued
- neutral
- moderately overvalued
- strongly overvalued

## Local setup

```bash
python -m venv .venv