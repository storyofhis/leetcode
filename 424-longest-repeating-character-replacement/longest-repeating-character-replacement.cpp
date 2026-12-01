class Solution {
public:
    int characterReplacement(string s, int k) {
        int n = s.size();
        int left = 0, ans = 0, maxFreq = 0;
        unordered_map<char, int> mp;

        for (int right = 0; right < n; right++) {
            mp[s[right]]++;
            maxFreq = max(maxFreq, mp[s[right]]);

            // harus diganti = panjang window - huruf terbanyak
            while ((right - left + 1) - maxFreq > k) {
                mp[s[left]]--;
                left++;
            }

            ans = max(ans, right - left + 1);
        }
        return ans;
    }
};