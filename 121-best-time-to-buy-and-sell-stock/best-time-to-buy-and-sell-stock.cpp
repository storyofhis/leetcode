class Solution {
public:
    int maxProfit(vector<int>& prices) {
        int ans = 0;
        int left = 0;
        int right = 1;

        while (right != prices.size()) {
            if (prices[left] < prices[right]) {
                int curr = prices[right] - prices[left];
                ans = max(ans, curr);
            } else { left = right; }
            right++;
        }

        return ans;
    }
};