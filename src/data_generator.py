"""
Synthetic Data Generator for TurboTax Refund Prediction Demo

Generates realistic taxpayer historical data and refund status records
based on IRS processing patterns and filing characteristics.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import hashlib
import uuid
from typing import Tuple
import os


class RefundDataGenerator:
    """
    Generates synthetic taxpayer and refund data for ML training.
    
    Simulates realistic patterns based on:
    - IRS processing timelines (21 days for e-file, 6-8 weeks for paper)
    - Filing complexity factors
    - Seasonal variations
    - Historical taxpayer behavior
    """
    
    # IRS Status progression
    STATUSES = ['FILED', 'RECEIVED', 'PROCESSING', 'APPROVED', 'SENT', 'COMPLETED']
    
    # Base processing days by filing method
    BASE_DAYS = {
        'E_FILE': 14,      # Average 14 days for e-file
        'PAPER': 42        # Average 6 weeks for paper
    }
    
    # Complexity multipliers
    SCHEDULE_DELAY = {
        'schedule_c': 3,   # Business income adds ~3 days
        'schedule_d': 2,   # Capital gains adds ~2 days
        'schedule_e': 4,   # Rental/partnership adds ~4 days
    }
    
    def __init__(self, seed: int = 42):
        """Initialize generator with random seed for reproducibility."""
        np.random.seed(seed)
        self.seed = seed
        
    def _generate_ssn_hash(self) -> str:
        """Generate a realistic SSN hash."""
        fake_ssn = f"{np.random.randint(100, 999)}-{np.random.randint(10, 99)}-{np.random.randint(1000, 9999)}"
        return hashlib.sha256(fake_ssn.encode()).hexdigest()[:64]
    
    def _calculate_processing_days(
        self,
        filing_method: str,
        uses_schedule_c: bool,
        uses_schedule_d: bool,
        uses_schedule_e: bool,
        num_forms: int,
        has_issues: bool,
        refund_amount: float,
        num_audits: int,
        filing_week: int
    ) -> int:
        """
        Calculate realistic processing days based on filing characteristics.
        
        This is the 'ground truth' function that our ML model will learn to approximate.
        """
        # Base processing time
        days = self.BASE_DAYS[filing_method]
        
        # Add delays for complex schedules
        if uses_schedule_c:
            days += self.SCHEDULE_DELAY['schedule_c']
        if uses_schedule_d:
            days += self.SCHEDULE_DELAY['schedule_d']
        if uses_schedule_e:
            days += self.SCHEDULE_DELAY['schedule_e']
        
        # More forms = more processing time
        days += max(0, (num_forms - 5) * 0.5)
        
        # Issues cause significant delays
        if has_issues:
            days += np.random.randint(7, 21)
        
        # Large refunds get extra scrutiny
        if refund_amount > 10000:
            days += np.random.randint(2, 5)
        elif refund_amount > 5000:
            days += np.random.randint(1, 3)
        
        # Previous audit history adds delays
        days += num_audits * 2
        
        # Peak season (weeks 6-12, mid-Feb to early Apr) adds delays
        if 6 <= filing_week <= 12:
            days += np.random.randint(2, 7)
        
        # Add some random noise
        days += np.random.normal(0, 2)
        
        return max(7, int(days))  # Minimum 7 days
    
    def generate_taxpayer_features(self, n_samples: int) -> pd.DataFrame:
        """
        Generate taxpayer historical features.
        
        Features based on the design doc:
        - years_of_filing
        - avg_refund_amount_3y
        - avg_income_3y
        - num_amended_returns
        - num_audits
        - typical_num_forms
        - uses_schedule_c/d/e
        - address_changes_5y
        """
        data = []
        
        for i in range(n_samples):
            taxpayer_id = str(uuid.uuid4())
            ssn_hash = self._generate_ssn_hash()
            
            # Generate realistic taxpayer profile
            years_of_filing = np.random.randint(1, 30)
            income_tier = np.random.choice(['low', 'medium', 'high'], p=[0.3, 0.5, 0.2])
            
            if income_tier == 'low':
                avg_income = np.random.uniform(20000, 50000)
                avg_refund = np.random.uniform(500, 2500)
            elif income_tier == 'medium':
                avg_income = np.random.uniform(50000, 120000)
                avg_refund = np.random.uniform(1500, 5000)
            else:
                avg_income = np.random.uniform(120000, 500000)
                avg_refund = np.random.uniform(3000, 15000)
            
            # Business owners more likely to use Schedule C
            is_business_owner = np.random.random() < 0.15
            uses_schedule_c = is_business_owner or np.random.random() < 0.05
            
            # Investors use Schedule D
            uses_schedule_d = (income_tier == 'high' and np.random.random() < 0.4) or np.random.random() < 0.1
            
            # Rental property owners use Schedule E
            uses_schedule_e = np.random.random() < 0.08
            
            # Number of forms correlates with complexity
            base_forms = 3
            if uses_schedule_c:
                base_forms += 2
            if uses_schedule_d:
                base_forms += 1
            if uses_schedule_e:
                base_forms += 2
            typical_num_forms = base_forms + np.random.randint(0, 4)
            
            # Amended returns and audits are rare
            num_amended = np.random.choice([0, 1, 2, 3], p=[0.85, 0.10, 0.04, 0.01])
            num_audits = np.random.choice([0, 1, 2], p=[0.95, 0.04, 0.01])
            
            # Address changes
            address_changes = np.random.choice([0, 1, 2, 3, 4], p=[0.5, 0.25, 0.15, 0.07, 0.03])
            
            data.append({
                'taxpayer_id': taxpayer_id,
                'ssn_hash': ssn_hash,
                'years_of_filing': years_of_filing,
                'avg_refund_amount_3y': round(avg_refund, 2),
                'avg_income_3y': round(avg_income, 2),
                'num_amended_returns': num_amended,
                'num_audits': num_audits,
                'typical_num_forms': typical_num_forms,
                'uses_schedule_c': uses_schedule_c,
                'uses_schedule_d': uses_schedule_d,
                'uses_schedule_e': uses_schedule_e,
                'address_changes_5y': address_changes,
                'income_tier': income_tier
            })
        
        return pd.DataFrame(data)
    
    def generate_filing_records(
        self,
        taxpayers_df: pd.DataFrame,
        tax_year: int = 2024,
        start_date: datetime = None,
        end_date: datetime = None
    ) -> pd.DataFrame:
        """
        Generate filing records with refund status for training.
        
        Each record represents a tax filing with:
        - Filing characteristics
        - Current status
        - Actual processing days (target variable)
        """
        if start_date is None:
            start_date = datetime(tax_year, 1, 15)  # Filing season starts mid-Jan
        if end_date is None:
            end_date = datetime(tax_year, 4, 15)    # Tax day
        
        records = []
        
        for _, taxpayer in taxpayers_df.iterrows():
            # Random filing date during tax season
            days_range = (end_date - start_date).days
            filing_offset = np.random.randint(0, days_range)
            filing_date = start_date + timedelta(days=filing_offset)
            filing_week = filing_date.isocalendar()[1]
            
            # Filing method (85% e-file, 15% paper)
            filing_method = np.random.choice(['E_FILE', 'PAPER'], p=[0.85, 0.15])
            
            # Refund method
            refund_method = np.random.choice(['DIRECT_DEPOSIT', 'CHECK'], p=[0.92, 0.08])
            
            # Current refund amount (slightly varies from 3-year average)
            refund_amount = taxpayer['avg_refund_amount_3y'] * np.random.uniform(0.7, 1.3)
            refund_amount = max(0, round(refund_amount, 2))
            
            # Issues flag (rare)
            has_issues = np.random.random() < 0.05
            requires_additional_info = has_issues and np.random.random() < 0.6
            
            # Calculate actual processing days (this is our target)
            processing_days = self._calculate_processing_days(
                filing_method=filing_method,
                uses_schedule_c=taxpayer['uses_schedule_c'],
                uses_schedule_d=taxpayer['uses_schedule_d'],
                uses_schedule_e=taxpayer['uses_schedule_e'],
                num_forms=taxpayer['typical_num_forms'],
                has_issues=has_issues,
                refund_amount=refund_amount,
                num_audits=taxpayer['num_audits'],
                filing_week=filing_week
            )
            
            # Simulate current status based on days elapsed
            days_since_filing = np.random.randint(0, processing_days + 10)
            
            if days_since_filing >= processing_days:
                current_status = 'COMPLETED'
                days_remaining = 0
            elif days_since_filing >= processing_days * 0.9:
                current_status = 'SENT'
                days_remaining = processing_days - days_since_filing
            elif days_since_filing >= processing_days * 0.7:
                current_status = 'APPROVED'
                days_remaining = processing_days - days_since_filing
            elif days_since_filing >= processing_days * 0.2:
                current_status = 'PROCESSING'
                days_remaining = processing_days - days_since_filing
            elif days_since_filing >= 2:
                current_status = 'RECEIVED'
                days_remaining = processing_days - days_since_filing
            else:
                current_status = 'FILED'
                days_remaining = processing_days - days_since_filing
            
            # Calculate dates
            irs_received_date = filing_date + timedelta(days=min(2, days_since_filing))
            expected_refund_date = filing_date + timedelta(days=processing_days)
            
            records.append({
                'filing_id': str(uuid.uuid4()),
                'taxpayer_id': taxpayer['taxpayer_id'],
                'tax_year': tax_year,
                'filing_date': filing_date.strftime('%Y-%m-%d'),
                'filing_method': filing_method,
                'refund_method': refund_method,
                'refund_amount': refund_amount,
                'current_status': current_status,
                'has_issues': has_issues,
                'requires_additional_info': requires_additional_info,
                'irs_received_date': irs_received_date.strftime('%Y-%m-%d'),
                'expected_refund_date': expected_refund_date.strftime('%Y-%m-%d'),
                'processing_days': processing_days,
                'days_remaining': max(0, days_remaining),
                'filing_week': filing_week,
                
                # Include taxpayer features for training
                'years_of_filing': taxpayer['years_of_filing'],
                'avg_refund_amount_3y': taxpayer['avg_refund_amount_3y'],
                'avg_income_3y': taxpayer['avg_income_3y'],
                'num_amended_returns': taxpayer['num_amended_returns'],
                'num_audits': taxpayer['num_audits'],
                'typical_num_forms': taxpayer['typical_num_forms'],
                'uses_schedule_c': taxpayer['uses_schedule_c'],
                'uses_schedule_d': taxpayer['uses_schedule_d'],
                'uses_schedule_e': taxpayer['uses_schedule_e'],
                'address_changes_5y': taxpayer['address_changes_5y'],
            })
        
        return pd.DataFrame(records)
    
    def generate_training_dataset(
        self,
        n_taxpayers: int = 50000,
        tax_year: int = 2024
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Generate complete training dataset with taxpayer profiles and filing records.
        
        Args:
            n_taxpayers: Number of taxpayer profiles to generate
            tax_year: Tax year for filing records
            
        Returns:
            Tuple of (taxpayers_df, filings_df)
        """
        print(f"Generating {n_taxpayers:,} taxpayer profiles...")
        taxpayers_df = self.generate_taxpayer_features(n_taxpayers)
        
        print(f"Generating filing records for tax year {tax_year}...")
        filings_df = self.generate_filing_records(taxpayers_df, tax_year)
        
        print(f"Generated {len(filings_df):,} filing records")
        
        return taxpayers_df, filings_df


def main():
    """Generate and save training data."""
    output_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')
    os.makedirs(output_dir, exist_ok=True)
    
    generator = RefundDataGenerator(seed=42)
    
    # Generate datasets for multiple years to simulate historical data
    all_taxpayers = []
    all_filings = []
    
    for year in [2022, 2023, 2024]:
        print(f"\n{'='*50}")
        print(f"Generating data for tax year {year}")
        print('='*50)
        
        taxpayers_df, filings_df = generator.generate_training_dataset(
            n_taxpayers=25000,  # 25k per year = 75k total
            tax_year=year
        )
        
        all_taxpayers.append(taxpayers_df)
        all_filings.append(filings_df)
    
    # Combine all years
    combined_filings = pd.concat(all_filings, ignore_index=True)
    
    # Save to CSV
    combined_filings.to_csv(os.path.join(output_dir, 'training_data.csv'), index=False)
    print(f"\n✅ Saved {len(combined_filings):,} records to data/training_data.csv")
    
    # Print summary statistics
    print("\n📊 Dataset Summary:")
    print(f"   Total records: {len(combined_filings):,}")
    print(f"   Tax years: {combined_filings['tax_year'].unique().tolist()}")
    print(f"   E-file vs Paper: {(combined_filings['filing_method'] == 'E_FILE').mean()*100:.1f}% / {(combined_filings['filing_method'] == 'PAPER').mean()*100:.1f}%")
    print(f"   Avg processing days: {combined_filings['processing_days'].mean():.1f}")
    print(f"   Status distribution:")
    for status in ['FILED', 'RECEIVED', 'PROCESSING', 'APPROVED', 'SENT', 'COMPLETED']:
        pct = (combined_filings['current_status'] == status).mean() * 100
        print(f"      {status}: {pct:.1f}%")


if __name__ == '__main__':
    main()

