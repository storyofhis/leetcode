class Solution {
    // [1,5,4,2,9,9,9], k = 3
    // 
public:
    long long maximumSubarraySum(vector<int>& nums, int k) {
        int n = nums.size();
        long long ans = 0;
        long long currentSum = 0;
        int begin = 0;
        int end = 0;

        unordered_map<int, int> numToIndex;

        while (end < n) {
            int currNum = nums[end]; // 1,5,4,2,9,9,9
            int lastOccurrence = (numToIndex.count(currNum) ? numToIndex[currNum] : -1); // -1,-1,-1,-1,-1,4,5
            cout << lastOccurrence << " ";

            while (begin <= lastOccurrence || end - begin + 1 > k) { // 3-0+1>3, 3-1+1 !> 3, 4-1+1>3, 4-2+1 !> 3, 2<=4 OR 5-2+1>3, 3<=4, 4<=4, 5<=5
                currentSum -= nums[begin]; // 10-1=9, 11-5=6, 15-4=11, 11-2=9, 9-9=0, 9-9=0
                begin++; // 1,2,3,4,5,6
            }

            numToIndex[currNum] = end; // 1:0, 5:1, 4:2, 2:3, 9:4, 9:5, 9:6
            currentSum += nums[end]; // 1, 1+5=6, 6+4=10, 9+2=11, 6+9=15, 0+9=9, 0+9=9
            if (end - begin + 1 == k) {  // 1-0+1!=3, 2-0+1==3, 3-1+1==3, 4-2+1==3, 5-5+1!=3, 6-6+1!=3
                ans = max(ans, currentSum); // 10, 11, 15
            }
            end++; // 1,2,3,4,5,6,7
        }
        return ans; // 15
    }
};